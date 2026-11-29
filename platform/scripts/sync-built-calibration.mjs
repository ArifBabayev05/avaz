import { copyFile, readFile, readdir, writeFile } from "node:fs/promises";

const sourcePath = "public/data/private-calibration.json";
const clientPath = "dist/client/data/private-calibration.json";
const pageDirectory = "dist/server/_next/static";
const pageFiles = (await readdir(pageDirectory)).filter(
  (name) => name.startsWith("page-") && name.endsWith(".js"),
);
if (pageFiles.length !== 1) {
  throw new Error(`Expected one built page module, found ${pageFiles.length}`);
}
const pagePath = `${pageDirectory}/${pageFiles[0]}`;

const source = JSON.parse(await readFile(sourcePath, "utf8"));
const page = await readFile(pagePath, "utf8");
const startMarker = ",a=";
const endMarker = ",o=e(";
const start = page.indexOf(startMarker);
const end = page.indexOf(endMarker, start);

if (start < 0 || end < 0 || page.indexOf(startMarker, start + 1) >= 0) {
  throw new Error("Built calibration payload marker is missing or ambiguous");
}

const replacement = `,a=${JSON.stringify(source)}`;
await writeFile(pagePath, page.slice(0, start) + replacement + page.slice(end), "utf8");
await copyFile(sourcePath, clientPath);
console.log(`Synced ${source.metrics.micro_word_accuracy} into the built dashboard`);
