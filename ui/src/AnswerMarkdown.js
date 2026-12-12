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
  let listStack = [];
  let codeLines = [];
  let inCodeBlock = false;
  let codeTargetItem = null;

  const parseListLine = (rawLine) => {
    const match = rawLine.match(/^(\s*)([-*]|\d+\.)\s+(.*)$/);
    if (!match) return null;
    const indent = match[1].replace(/\t/g, "  ").length;
    const isOrdered = /\d+\./.test(match[2]);
    return {
      indent,
      type: isOrdered ? "ordered" : "unordered",
      start: isOrdered ? Math.max(1, Number(match[2].slice(0, -1))) : 1,
      text: match[3],
    };
  };

  const peekNextNonEmpty = (startIndex) => {
    for (let idx = startIndex; idx < lines.length; idx += 1) {
      if (lines[idx].trim()) return idx;
    }
    return -1;
  };

  const renderCodeBlockNode = (linesToRender, keyPrefix, nested = false) => (
    <pre
      key={keyPrefix}
      className={`${
        nested ? "mt-2 " : ""
      }overflow-x-auto rounded-2xl border border-white/10 bg-black/30 p-4 text-xs leading-6 text-zinc-100`}
    >
      <code>{linesToRender.join("\n")}</code>
    </pre>
  );

  const renderListNode = (node, keyPrefix, nested = false) => {
    const ListTag = node.type === "ordered" ? "ol" : "ul";
    return (
      <ListTag
        key={keyPrefix}
        start={node.type === "ordered" && node.start > 1 ? node.start : undefined}
        className={`${node.type === "ordered" ? "list-decimal" : "list-disc"} ${
          nested ? "mt-2 space-y-1.5" : "space-y-2"
        } pl-5 text-sm leading-7 text-zinc-100`}
      >
        {node.items.map((item, index) => (
          <li key={`${keyPrefix}-li-${index}`}>
            {render(item.text)}
            {(item.children || []).map((child, childIdx) =>
              child.kind === "code"
                ? renderCodeBlockNode(
                    child.lines,
                    `${keyPrefix}-li-${index}-code-${childIdx}`,
                    true,
                  )
                : renderListNode(
                    child.node,
                    `${keyPrefix}-li-${index}-sub-${childIdx}`,
                    true,
                  ),
            )}
          </li>
        ))}
      </ListTag>
    );
  };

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
    if (!listStack.length) return;
    const rootList = listStack[0];
    if (rootList.items.length) {
      elements.push(renderListNode(rootList, `list-${elements.length}`));
    }
    listStack = [];
  };

  const flushCodeBlock = () => {
    if (!codeLines.length) {
      codeTargetItem = null;
      return;
    }
    if (codeTargetItem) {
      codeTargetItem.children.push({ kind: "code", lines: [...codeLines] });
    } else {
      elements.push(renderCodeBlockNode(codeLines, `code-${elements.length}`));
    }
    codeLines = [];
    codeTargetItem = null;
  };

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const trimmed = line.trim();
    if (trimmed.startsWith("```")) {
      flushParagraph();
      if (inCodeBlock) {
        flushCodeBlock();
        inCodeBlock = false;
      } else {
        const indentedInList = listStack.length > 0 && /^\s{2,}/.test(line);
        if (indentedInList) {
          const activeList = listStack[listStack.length - 1];
          codeTargetItem = activeList.items[activeList.items.length - 1] || null;
        } else {
          flushList();
          codeTargetItem = null;
        }
        inCodeBlock = true;
      }
      continue;
    }
    if (inCodeBlock) {
      codeLines.push(line);
      continue;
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
      continue;
    }

    const listInfo = parseListLine(line);
    if (listInfo) {
      flushParagraph();
      if (!listStack.length) {
        listStack.push({
          type: listInfo.type,
          indent: listInfo.indent,
          start: listInfo.start,
          items: [{ text: listInfo.text, children: [] }],
        });
        continue;
      }

      const currentTop = listStack[listStack.length - 1];
      if (listInfo.indent > currentTop.indent && currentTop.items.length > 0) {
        const nestedList = {
          type: listInfo.type,
          indent: listInfo.indent,
          start: listInfo.start,
          items: [{ text: listInfo.text, children: [] }],
        };
        currentTop.items[currentTop.items.length - 1].children.push({
          kind: "list",
          node: nestedList,
        });
        listStack.push(nestedList);
        continue;
      }

      while (
        listStack.length > 1 &&
        listInfo.indent < listStack[listStack.length - 1].indent
      ) {
        listStack.pop();
      }
      const activeList = listStack[listStack.length - 1];
      if (activeList.type === listInfo.type) {
        activeList.items.push({ text: listInfo.text, children: [] });
      } else {
        flushList();
        listStack.push({
          type: listInfo.type,
          indent: listInfo.indent,
          start: listInfo.start,
          items: [{ text: listInfo.text, children: [] }],
        });
      }
      continue;
    }

    if (!trimmed) {
      flushParagraph();
      if (listStack.length) {
        const nextIdx = peekNextNonEmpty(i + 1);
        const nextList = nextIdx !== -1 ? parseListLine(lines[nextIdx]) : null;
        const nextIndentedFence =
          nextIdx !== -1 && /^\s{2,}```/.test(lines[nextIdx]);
        const continuesList =
          nextIndentedFence ||
          (nextList &&
            (nextList.indent > listStack[listStack.length - 1].indent ||
              listStack.some(
                (frame) => nextList.type === frame.type && nextList.indent >= frame.indent,
              )));
        if (!continuesList) {
          flushList();
        }
      }
      continue;
    }

    if (listStack.length && /^\s{2,}/.test(line)) {
      const activeList = listStack[listStack.length - 1];
      if (activeList.items.length) {
        const lastItem = activeList.items[activeList.items.length - 1];
        lastItem.text = `${lastItem.text} ${trimmed}`;
        continue;
      }
    }

    flushList();
    paragraph.push(trimmed);
  }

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
