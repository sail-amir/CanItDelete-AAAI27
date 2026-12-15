"use strict";

const crypto = require("crypto");
const fs = require("fs");
const parser = require("@babel/parser");
const parserVersion = require("@babel/parser/package.json").version;
const source = fs.readFileSync(0, "utf8");

const ignoredKeys = new Set([
  "start", "end", "loc", "range", "extra", "errors", "comments", "tokens",
  "leadingComments", "innerComments", "trailingComments",
]);

function normalize(value) {
  if (Array.isArray(value)) return value.map(normalize);
  if (value !== null && typeof value === "object") {
    const result = {};
    for (const key of Object.keys(value).sort()) {
      if (!ignoredKeys.has(key)) result[key] = normalize(value[key]);
    }
    return result;
  }
  return value;
}

function tokenLabel(token) {
  if (token.type && typeof token.type.label === "string") return token.type.label;
  if (token.type && typeof token.type.keyword === "string") return token.type.keyword;
  return String(token.type || "unknown");
}

try {
  const ast = parser.parse(source, {
    sourceType: "unambiguous",
    allowAwaitOutsideFunction: true,
    allowReturnOutsideFunction: true,
    attachComment: true,
    errorRecovery: false,
    tokens: true,
    plugins: [
      ["flow", {all: true, enums: true}], "jsx", "decorators-legacy",
      "classProperties", "classPrivateProperties", "classPrivateMethods",
      "exportDefaultFrom", "exportNamespaceFrom", "importMeta", "topLevelAwait",
    ],
  });
  const normalized = JSON.stringify(normalize(ast.program));
  const structureDigest = crypto.createHash("sha256").update(normalized, "utf8").digest("hex");
  const tokens = (ast.tokens || [])
    .filter(function (token) { return !String(token.type).startsWith("Comment"); })
    .filter(function (token) { return tokenLabel(token) !== "eof"; })
    .map(function (token) {
      const value = token.value === null || token.value === undefined ? "" : token.value;
      return tokenLabel(token) + ":" + String(value);
    });
  const comments = (ast.comments || []).map(function (comment) {
    return {
      text: source.slice(comment.start, comment.end),
      payload: String(comment.value || "").trim(),
      start_line: comment.loc.start.line,
      end_line: comment.loc.end.line,
    };
  });
  process.stdout.write(JSON.stringify({
    parser_version: parserVersion,
    structure_digest: structureDigest,
    tokens: tokens,
    comments: comments,
  }));
} catch (error) {
  process.stderr.write(String(error.name || "Error") + ": " + String(error.message || error) + "\n");
  process.exit(2);
}
