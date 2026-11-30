/**
 * Gladia pre-recorded transcription `/v2/pre-recorded`: upload the audio,
 * start a job, poll until it is done, map its utterances to segments, then
 * ask Gladia to delete the job and its audio.
 */
import { z } from "zod";
import { readFile } from "node:fs/promises";
import { throwIfAborted } from "../audio.js";
import { toTimeline } from "../chunking.js";
import type { HostedProviderConfig } from "../types.js";
import { languageCode, speakerField, type AudioInput, type EngineOutput } from "./common.js";
import { joinUrl, ProviderError, request, requestJson, sleep, tryPollJson } from "./http.js";

export const GLADIA_BASE_URL = "https://api.gladia.io";

/** How long the clean-up request may take; it never holds up the transcript for longer. */
const DELETE_TIMEOUT_MS = 10_000;

const Upload = z.object({ audio_url: z.string().min(1) }).passthrough();

const Created = z.object({ id: z.string().min(1) }).passthrough();

const Utterance = z
  .object({
    start: z.number(),
    end: z.number(),
    text: z.string(),
    speaker: z.union([z.string(), z.number()]).nullish(),
    language: z.string().nullish(),
  })
  .passthrough();

const Job = z
  .object({
    id: z.string().min(1),
    status: z.string(),
    result: z
      .object({
        transcription: z
          .object({
            languages: z.array(z.string()).nullish(),
            utterances: z.array(Utterance).nullish(),
          })
          .passthrough()
          .nullish(),
      })
      .passthrough()
      .nullish(),
  })
  .passthrough();

export interface GladiaLimits {
  pollIntervalMs?: number;
  /** Give up after this long; long recordings take a while to process. */
  timeoutMs?: number;
}

export async function transcribeGladia(
  input: AudioInput,
  config: HostedProviderConfig & { diarize?: boolean },
  limits: GladiaLimits = {},
): Promise<EngineOutput> {
  const provider = "gladia";
  const base = config.baseUrl || GLADIA_BASE_URL;
  const model = config.model?.trim() || undefined;
  const auth = { "x-gladia-key": config.apiKey };
  const pollMs = limits.pollIntervalMs ?? 3000;
  const timeoutMs = limits.timeoutMs ?? 60 * 60 * 1000;

  throwIfAborted(input.signal);
  const audio = await readFile(input.wavPath);
  const form = new FormData();
  form.append("audio", new Blob([new Uint8Array(audio)], { type: "audio/wav" }), "audio.wav");
  const up = Upload.safeParse(
    await requestJson(provider, joinUrl(base, "v2/upload"), { method: "POST", headers: auth, body: form }, input.signal),
  );
  if (!up.success) throw new ProviderError(provider, 200, "upload answer had no audio_url");
  input.onProgress?.(0.2);

  const body: Record<string, unknown> = { audio_url: up.data.audio_url };
  // With no language Gladia detects it.
  if (config.language) body.language_config = { languages: [config.language] };
  if (model) body.model = model;
  if (config.diarize) body.diarization = true;
  const created = Created.safeParse(
    await requestJson(
      provider,
      joinUrl(base, "v2/pre-recorded"),
      { method: "POST", headers: { ...auth, "Content-Type": "application/json" }, body: JSON.stringify(body) },
      input.signal,
    ),
  );
  if (!created.success) throw new ProviderError(provider, 200, "unexpected answer shape");

  const jobUrl = joinUrl(base, `v2/pre-recorded/${encodeURIComponent(created.data.id)}`);
  try {
    const job = await pollUntilDone(provider, jobUrl, auth, input, pollMs, timeoutMs);
    const transcription = job.result?.transcription;
    const utterances = transcription?.utterances ?? [];
    // Times are seconds.
    const segments = utterances
      .filter((u) => u.text.trim() !== "" && Number.isFinite(u.start) && Number.isFinite(u.end))
      .map((u) => {
        const start = Math.max(0, u.start);
        return { start, end: Math.max(u.end, start), text: u.text.trim(), ...speakerField(u.speaker, config.diarize) };
      });
    input.onProgress?.(1);
    return {
      segments: toTimeline(segments, input.info.durationSec),
      language: config.language ?? languageCode(transcription?.languages?.[0] ?? utterances[0]?.language),
      engine: `gladia${model ? `:${model}` : ""}`,
      gaps: [],
    };
  } finally {
    await deleteJob(provider, jobUrl, auth);
  }
}

async function pollUntilDone(
  provider: string,
  jobUrl: string,
  auth: Record<string, string>,
  input: AudioInput,
  pollMs: number,
  timeoutMs: number,
): Promise<z.infer<typeof Job>> {
  const started = Date.now();
  const deadline = new AbortController();
  const timeoutError = new ProviderError(provider, undefined, "timed out waiting for the transcript");
  const pollSignal = input.signal ? AbortSignal.any([input.signal, deadline.signal]) : deadline.signal;
  const timer = setTimeout(() => deadline.abort(timeoutError), timeoutMs);
  const pollFailures = { count: 0 };
  try {
    for (;;) {
      await sleep(pollMs, pollSignal);
      const raw = await tryPollJson(provider, jobUrl, { headers: auth }, pollSignal, pollFailures);
      if (raw === null) continue;
      const next = Job.safeParse(raw);
      if (!next.success) throw new ProviderError(provider, 200, "unexpected answer shape");
      if (next.data.status === "done") return next.data;
      // Gladia reports only an error code; nothing from the answer goes into the message.
      if (next.data.status === "error") throw new ProviderError(provider, undefined, "the provider reported an error for this audio");
      input.onProgress?.(Math.min(0.95, 0.2 + (Date.now() - started) / Math.max(60_000, input.info.durationSec * 300)));
    }
  } catch (err) {
    if (pollSignal.reason === timeoutError) throw timeoutError;
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Ask Gladia to delete the job, its transcript and the uploaded audio, as soon
 * as the transcript is read (or the job failed, timed out or was cancelled).
 * Best effort: a failed delete never fails or delays the transcription past
 * DELETE_TIMEOUT_MS, and Gladia's own retention applies then.
 */
async function deleteJob(provider: string, jobUrl: string, auth: Record<string, string>): Promise<void> {
  try {
    const res = await request(provider, jobUrl, { method: "DELETE", headers: auth }, AbortSignal.timeout(DELETE_TIMEOUT_MS));
    await res.body?.cancel().catch(() => undefined);
  } catch {
    // Ignored: see above.
  }
}
