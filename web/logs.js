"use strict";

// Streaming fetch keeps the bearer key in headers, never in the URL.
function createLogParser(accept) {
  let pending = "";
  return chunk => {
    pending += chunk;
    if (pending.length > 8 * 1024 * 1024) throw new Error("Oversized log frame");
    let boundary;
    while ((boundary = pending.indexOf("\n\n")) >= 0) {
      const frame = pending.slice(0, boundary);
      pending = pending.slice(boundary + 2);
      const data = frame.split("\n").filter(x => x.startsWith("data:")).map(x => x.slice(5).replace(/^ /, "")).join("\n");
      if (data) {
        try {
          accept(JSON.parse(data));
        } catch (_err) {
          // Ignore malformed log frame rather than aborting the stream parser.
        }
      }
    }
  };
}
if (typeof module !== "undefined") module.exports = { createLogParser };
