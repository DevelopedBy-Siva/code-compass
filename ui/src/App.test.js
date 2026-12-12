import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import axios from "axios";
import App from "./App";
import { MarkdownAnswer } from "./AnswerMarkdown";

jest.mock("axios", () => ({
  get: jest.fn(),
  post: jest.fn(),
}));
jest.mock("react-syntax-highlighter", () => {
  const PrismLight = ({ children }) => <pre>{children}</pre>;
  PrismLight.registerLanguage = jest.fn();
  return { PrismLight };
});
jest.mock("react-syntax-highlighter/dist/esm/styles/prism", () => ({ vscDarkPlus: {} }));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/bash", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/c", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/cpp", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/go", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/java", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/javascript", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/jsx", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/json", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/python", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/rust", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/tsx", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/typescript", () => ({}));
jest.mock("react-syntax-highlighter/dist/esm/languages/prism/yaml", () => ({}));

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

describe("repository loading and workspace controls", () => {
  let container;
  let root;

  beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    window.localStorage.clear();
    Element.prototype.scrollTo = jest.fn();
    axios.get.mockReset();
    axios.post.mockReset();
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
  });

  test("shows loading spinner immediately on submit and only clears it on error", async () => {
    axios.get.mockResolvedValue({ data: [] });
    let rejectPost;
    axios.post.mockImplementation(
      () =>
        new Promise((_resolve, reject) => {
          rejectPost = reject;
        }),
    );

    await act(async () => {
      root.render(<App />);
    });

    const input = container.querySelector('input[placeholder="Paste GitHub URL"]');
    const setter = Object.getOwnPropertyDescriptor(
      window.HTMLInputElement.prototype,
      "value",
    ).set;
    await act(async () => {
      setter.call(input, "https://github.com/encode/httpx");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });

    const button = container.querySelector('button[aria-label="Load repository"]');
    expect(button).not.toBeNull();
    expect(button.disabled).toBe(false);

    // Click submit: spinner must appear immediately while POST is still pending.
    await act(async () => {
      button.click();
    });

    const loadingButton = container.querySelector('button[aria-label="Loading repository"]');
    expect(loadingButton).not.toBeNull();
    expect(loadingButton.disabled).toBe(true);
    expect(loadingButton.querySelector(".animate-spin")).not.toBeNull();

    // Only when an error happens does the loading spinner go away.
    await act(async () => {
      rejectPost({ response: { data: { detail: "Repository not found" } } });
    });

    const resetButton = container.querySelector('button[aria-label="Load repository"]');
    expect(resetButton).not.toBeNull();
    expect(resetButton.disabled).toBe(false);
    expect(resetButton.querySelector(".animate-spin")).toBeNull();
    expect(container.textContent).toContain("Repository not found");
  });

  test("does not render Add repo button in workspace", async () => {
    axios.get.mockResolvedValue({
      data: [
        {
          id: 1,
          owner: "encode",
          name: "httpx",
          branch: "master",
          github_url: "https://github.com/encode/httpx",
          status: "indexed",
        },
      ],
    });

    await act(async () => {
      root.render(<App />);
    });

    expect(container.textContent).toContain("encode/httpx");
    expect(container.querySelector('button[aria-label="Add repository"]')).toBeNull();
    expect(container.textContent).not.toContain("Add repo");
  });
});
