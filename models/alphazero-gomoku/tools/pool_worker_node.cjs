#!/usr/bin/env node
"use strict";
// node:worker_threads wrapper that makes the browser engine file behave like
// the browser worker (installs its onmessage protocol handler).
const { parentPort, workerData } = require("worker_threads");
const fs = require("fs");
const self = globalThis;
self.importScripts = () => {};
self.postMessage = (msg) => parentPort.postMessage(msg);
parentPort.on("message", (m) => self.onmessage({ data: m }));
self.window = undefined;
eval(fs.readFileSync(workerData.enginePath, "utf8"));
