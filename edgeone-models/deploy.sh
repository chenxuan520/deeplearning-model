#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_ROOT="$(cd "${SCRIPT_DIR}/../models" && pwd)"
OUT_DIR="${SCRIPT_DIR}/public"
BASE_URL="${MODELS_BASE_URL:-https://models.androidftp.top}"

echo "=== 1. 清理并同步模型权重到 ${OUT_DIR} ==="
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/azgomoku" "${OUT_DIR}/sanguo-mini-lm"

# 1.1 AlphaZero Gomoku 模型权重与推理引擎
cp -r "${MODELS_ROOT}/alphazero-gomoku/public/." "${OUT_DIR}/azgomoku/"
chmod -R a+rX "${OUT_DIR}/azgomoku"

# 将 channels/*.json 中的域名改写为国内 CDN 地址，并生成 /azgomoku/model.json 别名
node -e '
const fs = require("fs");
const path = require("path");
const base = process.argv[1].replace(/\/$/, "") + "/azgomoku";
const channelsDir = process.argv[2];
for (const name of fs.readdirSync(channelsDir)) {
  if (!name.endsWith(".json")) continue;
  const full = path.join(channelsDir, name);
  const raw = fs.readFileSync(full, "utf8");
  const updated = raw.replaceAll("https://azgomoku.011203.xyz", base);
  fs.writeFileSync(full, updated, "utf8");
}
fs.copyFileSync(path.join(channelsDir, "stable.json"), path.join(path.dirname(channelsDir), "model.json"));
' "${BASE_URL}" "${OUT_DIR}/azgomoku/channels"

# 1.2 Sanguo Mini LM 基座与 SFT 模型权重及浏览器推理脚本
cp -r "${MODELS_ROOT}/sanguo-mini-lm/worker/public/." "${OUT_DIR}/sanguo-mini-lm/"
chmod -R a+rX "${OUT_DIR}/sanguo-mini-lm"

# 1.3 生成简洁索引页
cat > "${OUT_DIR}/index.html" <<HTML
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Model Weights CDN (EdgeOne Mainland)</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 20px; line-height: 1.6; }
    code { background: #f4f6f8; padding: 2px 6px; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>EdgeOne Makers 模型权重国内加速站</h1>
  <p>统一托管浏览器端模型权重（全站开启 CORS 与长期缓存）：</p>
  <ul>
    <li><strong>AlphaZero Gomoku</strong>：<code>/azgomoku/model.json</code>、<code>/azgomoku/channels/stable.json</code>、<code>/azgomoku/channels/webgpu.json</code></li>
    <li><strong>Sanguo Mini LM（基座）</strong>：<code>/sanguo-mini-lm/manifest.json</code>、<code>/sanguo-mini-lm/weights.bin</code>、<code>/sanguo-mini-lm/runner.js</code></li>
    <li><strong>Sanguo Mini LM（SFT）</strong>：<code>/sanguo-mini-lm/sft/manifest.json</code>、<code>/sanguo-mini-lm/sft/weights.bin</code></li>
  </ul>
</body>
</html>
HTML

echo "=== 2. 检查单文件体积是否超过 EdgeOne 25MB 限制 ==="
OVERSIZED=$(find "${OUT_DIR}" -type f -size +25M)
if [ -n "${OVERSIZED}" ]; then
  echo "错误：存在超过 25MB 的单文件，无法上传 EdgeOne Makers 免费版："
  echo "${OVERSIZED}"
  exit 1
fi
du -sh "${OUT_DIR}" "${OUT_DIR}/azgomoku" "${OUT_DIR}/sanguo-mini-lm"

echo "=== 3. 校验 edgeone.json 并部署至 EdgeOne Makers 中国大陆可用区 ==="
cd "${SCRIPT_DIR}"
edgeone validate
EDGEONE_PAGES_API_REGION=china EDGEONE_PAGES_ZONE_ID=zone-3yllcgojtew2 \
  edgeone makers deploy -n models -a chinese-mainland -e production --json
