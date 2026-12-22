// Opt-in data contribution pipeline — UPLOAD IS INTENTIONALLY STUBBED.
//
// Flow that already works end-to-end offline:
//   user opts in (Settings) -> every new scan is inserted into `upload_queue`
//   -> flushQueue() drains pending rows whenever we decide to try.
//
// TODO(backend): when the ingestion service exists:
//   1. Replace UPLOAD_ENDPOINT with the real URL.
//   2. Implement multipart upload of photo bytes + JSON metadata below.
//   3. On success call markUploaded(resultId); keep failures pending.
//   4. Add exponential backoff / Wi-Fi-only gating before production release.

import { isUploadConfigured, UPLOAD_ENDPOINT } from "../config";
import { nextPendingUploads } from "../db/db";

export { UPLOAD_ENDPOINT };
export function getUploadEndpoint(): string {
  return UPLOAD_ENDPOINT;
}

export interface FlushResult {
  uploaded: number;
  failed: number;
  configured: boolean;
  note: string;
}

export async function flushQueue(): Promise<FlushResult> {
  if (!isUploadConfigured()) {
    return {
      uploaded: 0,
      failed: 0,
      configured: false,
      note: "Upload endpoint not configured",
    };
  }

  const batch = nextPendingUploads(10);
  if (batch.length === 0) {
    return { uploaded: 0, failed: 0, configured: true, note: "Queue empty" };
  }

  // STUB: backend ingestion endpoint is not wired up yet.
  if (__DEV__) {
    console.log(
      `[uploader] STUB flush of ${batch.length} queued sample(s) to ${UPLOAD_ENDPOINT} skipped`,
    );
  }
  return {
    uploaded: 0,
    failed: 0,
    configured: true,
    note: `Backend (${UPLOAD_ENDPOINT}) not wired up yet`,
  };
}

