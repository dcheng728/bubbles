"use strict";

const runtime = "https://cdn.jsdelivr.net/pyodide/v0.29.4/full/";
const modules = ["__init__", "config", "model", "simulation", "measurements", "calibration"];

async function readSource(path) {
  const response = await fetch(new URL(path, self.location.href));
  if (!response.ok) throw new Error("Could not load " + path + " (" + response.status + ").");
  return response.text();
}

async function startLab() {
  importScripts(runtime + "pyodide.js");
  const pyodide = await loadPyodide({ indexURL: runtime });
  pyodide.FS.mkdir("/bubbles");
  await Promise.all([
    pyodide.loadPackage(["numpy", "scipy"]),
    ...modules.map(async name => {
      const filename = name + ".py";
      pyodide.FS.writeFile("/bubbles/" + filename, await readSource("../src/bubbles/" + filename));
    }),
    readSource("lab.py").then(source => pyodide.FS.writeFile("/lab.py", source)),
  ]);
  pyodide.runPython(
    "import sys\n" +
    "from functools import partial\n" +
    "sys.path.insert(0, '/')\n" +
    "from lab import make_lab, request, field_values\n" +
    "lab = make_lab()\n" +
    "lab_request = partial(request, lab)\n" +
    "lab_field = partial(field_values, lab)\n"
  );
  return { request: pyodide.globals.get("lab_request"), field: pyodide.globals.get("lab_field") };
}

const ready = startLab();
ready.catch(() => {}); // The request handler reports startup failures to the page.

function copyField(field) {
  const array = field();
  try {
    const view = array.getBuffer("f32");
    try {
      return view.data.slice();
    } finally {
      view.release();
    }
  } finally {
    array.destroy();
  }
}

self.onmessage = async ({ data: { id, path, data } }) => {
  try {
    const lab = await ready;
    const result = JSON.parse(lab.request(path, JSON.stringify(data ?? {})));
    if (result.error !== undefined) {
      self.postMessage({ id, error: result.error });
    } else if (path === "defaults" || path === "potential") {
      self.postMessage({ id, result });
    } else {
      result.field = copyField(lab.field);
      self.postMessage({ id, result }, [result.field.buffer]);
    }
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};
