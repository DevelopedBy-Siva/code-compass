import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MarkdownAnswer } from "./AnswerMarkdown";

describe("answer presentation", () => {
  test("renders the natural answer and a pinned inline citation link", () => {
    const markup = renderToStaticMarkup(
      <MarkdownAnswer
        value="The default timeout is five seconds. [1]"
        citations={[
          {
            source: 1,
            file_path: "httpx/_config.py",
            line_start: 45,
            line_end: 49,
          },
        ]}
        repo={{
          owner: "encode",
          name: "httpx",
          source_revision: "pinned-revision",
        }}
      />,
    );

    expect(markup).toContain("The default timeout is five seconds.");
    expect(markup).toContain(
      "https://github.com/encode/httpx/blob/pinned-revision/httpx/_config.py#L45-L49",
    );
    expect(markup).not.toContain(">Implementation</h3>");
  });

  test("renders explicit ordered lists as a single ol", () => {
    const markup = renderToStaticMarkup(
      <MarkdownAnswer value={"1. first\n2. second\n3. third"} />,
    );
    expect(markup.match(/<ol\b/g)).toHaveLength(1);
    expect(markup.match(/<li\b/g)).toHaveLength(3);
    expect(markup).toContain("<li>first</li><li>second</li><li>third</li>");
  });

  test("renders bullet lists as a single ul", () => {
    const markup = renderToStaticMarkup(
      <MarkdownAnswer value={"- first\n- second\n- third"} />,
    );
    expect(markup.match(/<ul\b/g)).toHaveLength(1);
    expect(markup.match(/<li\b/g)).toHaveLength(3);
    expect(markup).toContain("<li>first</li><li>second</li><li>third</li>");
  });

  test("keeps loose ordered lists and repeated 1. items in a single auto-numbered ol", () => {
    const repeatedTight = renderToStaticMarkup(
      <MarkdownAnswer value={"1. first\n1. second\n1. third"} />,
    );
    expect(repeatedTight.match(/<ol\b/g)).toHaveLength(1);
    expect(repeatedTight.match(/<li\b/g)).toHaveLength(3);

    const repeatedLoose = renderToStaticMarkup(
      <MarkdownAnswer value={"1. first\n\n1. second\n\n1. third"} />,
    );
    expect(repeatedLoose.match(/<ol\b/g)).toHaveLength(1);
    expect(repeatedLoose.match(/<li\b/g)).toHaveLength(3);

    const numberedLoose = renderToStaticMarkup(
      <MarkdownAnswer value={"1. first\n\n2. second\n\n3. third"} />,
    );
    expect(numberedLoose.match(/<ol\b/g)).toHaveLength(1);
    expect(numberedLoose.match(/<li\b/g)).toHaveLength(3);
  });

  test("keeps nested sub-bullets inside their parent ordered list item", () => {
    const markup = renderToStaticMarkup(
      <MarkdownAnswer
        value={
          "1. First step:\n" +
          "   - Sub detail A\n" +
          "   - Sub detail B\n" +
          "2. Second step:\n" +
          "   - Sub detail C"
        }
      />,
    );
    expect(markup.match(/<ol\b/g)).toHaveLength(1);
    expect(markup.match(/<ul\b/g)).toHaveLength(2);
    expect(markup).toContain("First step:<ul");
    expect(markup).toContain("Second step:<ul");
  });

  test("preserves start number when an ordered list resumes after a paragraph", () => {
    const markup = renderToStaticMarkup(
      <MarkdownAnswer value={"1. first\n\nIntermediate note.\n\n2. second"} />,
    );
    expect(markup.match(/<ol\b/g)).toHaveLength(2);
    expect(markup).toContain('start="2"');
  });

  test("renders citations inside ordered lists without breaking list structure", () => {
    const markup = renderToStaticMarkup(
      <MarkdownAnswer
        value={"1. First step [1]\n2. Second step [2]"}
        citations={[
          { source: 1, file_path: "src/a.py", line_start: 1, line_end: 5 },
          { source: 2, file_path: "src/b.py", line_start: 10, line_end: 20 },
        ]}
        repo={{
          owner: "owner",
          name: "repo",
          source_revision: "rev1",
        }}
      />,
    );
    expect(markup.match(/<ol\b/g)).toHaveLength(1);
    expect(markup.match(/<li\b/g)).toHaveLength(2);
    expect(markup).toContain("src/a.py#L1-L5");
    expect(markup).toContain("src/b.py#L10-L20");
  });

  test("keeps indented fenced code blocks inside their parent list item", () => {
    const markup = renderToStaticMarkup(
      <MarkdownAnswer
        value={
          "- First bullet\n" +
          "  ```python\n" +
          "  x = 1\n" +
          "  ```\n" +
          "- Second bullet"
        }
      />,
    );
    expect(markup.match(/<ul\b/g)).toHaveLength(1);
    expect(markup.match(/<li\b/g)).toHaveLength(2);
    expect(markup).toContain("<pre");
    expect(markup).toContain("First bullet<pre");
  });
});
