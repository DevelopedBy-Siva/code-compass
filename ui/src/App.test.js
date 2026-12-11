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
});
