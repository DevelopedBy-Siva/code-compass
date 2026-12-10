/**
 * Incremental Server-Sent Events parser for streaming Code Compass responses.
 * Preserves multi-byte UTF-8 sequences and event frames split across network chunks.
 */
export function parseSseFrame(frameText) {
  if (!frameText) return null;
  const lines = frameText.split("\n");
  let eventType = "message";
  const dataLines = [];

  for (const rawLine of lines) {
    if (!rawLine || rawLine.startsWith(":")) {
      continue;
    }
    const colonIdx = rawLine.indexOf(":");
    const field = colonIdx === -1 ? rawLine : rawLine.slice(0, colonIdx);
    let value = colonIdx === -1 ? "" : rawLine.slice(colonIdx + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      eventType = value || "message";
    } else if (field === "data") {
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  const rawData = dataLines.join("\n");
  try {
    return {
      event: eventType,
      data: JSON.parse(rawData),
    };
  } catch {
    return {
      event: eventType,
      data: { raw: rawData },
    };
  }
}

export async function consumeSseResponse(response, onEvent) {
  if (!response?.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processAvailableFrames = (flushAll = false) => {
    buffer = buffer.replace(/\r\n/g, "\n");
    buffer = flushAll
      ? buffer.replace(/\r/g, "\n")
      : buffer.replace(/\r(?!$)/g, "\n");
    let boundaryIndex = buffer.indexOf("\n\n");
    while (boundaryIndex !== -1) {
      const frame = buffer.slice(0, boundaryIndex);
      buffer = buffer.slice(boundaryIndex + 2);
      const parsed = parseSseFrame(frame);
      if (parsed) {
        onEvent(parsed.event, parsed.data);
      }
      boundaryIndex = buffer.indexOf("\n\n");
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      processAvailableFrames(false);
    }
    buffer += decoder.decode();
    processAvailableFrames(true);
    if (buffer.trim()) {
      const parsed = parseSseFrame(buffer.trim());
      if (parsed) {
        onEvent(parsed.event, parsed.data);
      }
    }
  } finally {
    try {
      await reader.cancel();
    } catch {
      // Stream already closed or aborted.
    }
  }
}
