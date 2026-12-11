import React from "react";

export function buildGitHubSourceUrl(repo, filePath, lineStart, lineEnd) {
  const owner = repo?.owner;
  const name = repo?.name;
  const ref = repo?.source_revision || repo?.branch;
  if (!owner || !name || !ref || !filePath) return null;
  const normalizedPath = String(filePath).replace(/^\/+/, "");
  if (!normalizedPath || normalizedPath.includes("..")) return null;
  const encodedPath = normalizedPath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
  const baseUrl = `https://github.com/${encodeURIComponent(owner)}/${encodeURIComponent(name)}/blob/${encodeURIComponent(ref)}/${encodedPath}`;
  if (lineStart && lineEnd) {
    return `${baseUrl}#L${lineStart}-L${lineEnd}`;
  }
  if (lineStart) {
    return `${baseUrl}#L${lineStart}`;
  }
  return baseUrl;
}

export function MarkdownAnswer({ value, citations = [], repo }) {
  const citationByNumber = new Map(
    citations.map((citation) => [Number(citation.source), citation]),
  );
  const render = (text) => renderInlineMarkdown(text, citationByNumber, repo);
  const lines = String(value || "").replace(/\r\n/g, "\n").split("\n");
  const elements = [];
  let paragraph = [];
  let listItems = [];
  let listType = null;
  let codeLines = [];
  let inCodeBlock = false;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    elements.push(
      <p key={`p-${elements.length}`} className="whitespace-pre-wrap text-sm leading-7 text-zinc-100">
        {render(paragraph.join(" "))}
      </p>,
    );
    paragraph = [];
  };

  const flushList = () => {
    if (!listItems.length) return;
    const ListTag = listType === "ordered" ? "ol" : "ul";
    elements.push(
      <ListTag
        key={`list-${elements.length}`}
        className={`${listType === "ordered" ? "list-decimal" : "list-disc"} space-y-2 pl-5 text-sm leading-7 text-zinc-100`}
      >
        {listItems.map((item, index) => (
          <li key={`li-${index}`}>{render(item)}</li>
        ))}
      </ListTag>,
    );
    listItems = [];
    listType = null;
  };

  const flushCodeBlock = () => {
    if (!codeLines.length) return;
    elements.push(
      <pre
        key={`code-${elements.length}`}
        className="overflow-x-auto rounded-2xl border border-white/10 bg-black/30 p-4 text-xs leading-6 text-zinc-100"
      >
        <code>{codeLines.join("\n")}</code>
      </pre>,
    );
    codeLines = [];
  };

  lines.forEach((line) => {
    const trimmed = line.trim();
    if (trimmed.startsWith("```")) {
      flushParagraph();
      flushList();
      if (inCodeBlock) {
        flushCodeBlock();
        inCodeBlock = false;
      } else {
        inCodeBlock = true;
      }
      return;
    }
    if (inCodeBlock) {
      codeLines.push(line);
      return;
    }

    const headingMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
    if (headingMatch) {
      flushParagraph();
      flushList();
      const level = headingMatch[1].length;
      const text = headingMatch[2];
      const className =
        level === 1
          ? "text-xl font-semibold text-white"
          : level === 2
            ? "text-lg font-semibold text-white"
            : "text-base font-semibold text-zinc-100";
      elements.push(
        <div key={`h-${elements.length}`} className={className}>
          {render(text)}
        </div>,
      );
      return;
    }

    const listMatch = trimmed.match(/^([-*]|\d+\.)\s+(.*)$/);
    if (listMatch) {
      flushParagraph();
      const nextListType = /\d+\./.test(listMatch[1]) ? "ordered" : "unordered";
      if (listType && listType !== nextListType) flushList();
      listType = nextListType;
      listItems.push(listMatch[2]);
      return;
    }
    if (!trimmed) {
      flushParagraph();
      flushList();
      return;
    }
    paragraph.push(trimmed);
  });

  flushParagraph();
  flushList();
  if (inCodeBlock || codeLines.length) flushCodeBlock();
  return <div className="space-y-4">{elements}</div>;
}

function renderInlineMarkdown(text, citationByNumber, repo) {
  const nodes = [];
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\)|\[\d+\])/g;
  let lastIndex = 0;
  let match;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) nodes.push(text.slice(lastIndex, match.index));
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code
          key={`code-${match.index}`}
          className="rounded bg-white/10 px-1.5 py-0.5 text-[0.95em] text-zinc-100"
        >
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(
        <strong key={`strong-${match.index}`} className="font-semibold text-white">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (/^\[\d+\]$/.test(token)) {
      const number = Number(token.slice(1, -1));
      const citation = citationByNumber.get(number);
      const sourceUrl = citation
        ? buildGitHubSourceUrl(
            repo,
            citation.file_path,
            citation.line_start,
            citation.line_end,
          )
        : null;
      nodes.push(
        sourceUrl ? (
          <a
            key={`citation-${match.index}`}
            href={sourceUrl}
            target="_blank"
            rel="noreferrer"
            aria-label={`Open source ${number}, ${citation.file_path}`}
            className="ml-0.5 font-mono text-[0.85em] font-semibold text-sky-300 hover:underline"
          >
            {token}
          </a>
        ) : (
          <span
            key={`citation-${match.index}`}
            className="ml-0.5 font-mono text-[0.85em] font-semibold text-sky-300"
          >
            {token}
          </span>
        ),
      );
    } else {
      const linkMatch = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (linkMatch && /^https?:\/\//i.test(linkMatch[2].trim())) {
        nodes.push(
          <a
            key={`link-${match.index}`}
            className="text-zinc-100 underline decoration-white/30 underline-offset-4 hover:decoration-white"
            href={linkMatch[2].trim()}
            target="_blank"
            rel="noreferrer"
          >
            {linkMatch[1]}
          </a>,
        );
      } else if (linkMatch) {
        nodes.push(linkMatch[1]);
      } else {
        nodes.push(token);
      }
    }
    lastIndex = match.index + token.length;
  }
  if (lastIndex < text.length) nodes.push(text.slice(lastIndex));
  return nodes;
}
