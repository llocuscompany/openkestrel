# Patch for `llocus.cc/kestrel` (`llocus-website/src/app/kestrel/page.tsx`)

Aligns `llocus.cc/kestrel` with OpenKestrel `v0.3.0` (one-line appliance install, `kestrel serve` / `kestrel up` / `kestrel doctor` / `kestrel key` / `kestrel api expose`, native OpenAI + Anthropic `/v1/messages` gateway, and permanent Zero Weight Mutation invariant).

> Note: Keep `pip install openkestrel` in the copy ONLY after PyPI publication of `openkestrel==0.3.0` is live (see Phase 0 audit: PyPI returned HTTP 404 prior to `v0.3.0`). Until then, lead with the one-line `install.sh` command.

```diff
--- a/src/app/kestrel/page.tsx
+++ b/src/app/kestrel/page.tsx
@@ -16,7 +16,7 @@ import { openkestrelHref, pilotHref, siteUrl } from "@/content/site";
 const description =
-  "Kestrel is llocus's AI serving optimizer, frontier kernel suite (Subquadratizer), and statistical swap-control accuracy certifier. Up to 1.71× higher multi-user throughput on top of vLLM FP8 defaults.";
+  "Kestrel is llocus's zero-dependency AI serving appliance (OpenAI + native Anthropic /v1/messages gateway), frontier kernel suite, and statistical swap-control accuracy certifier — with strict Zero Weight Mutation.";
 
 const ogImage = "/social/llocus-kestrel.jpg";
 
@@ -39,7 +39,7 @@ export const metadata: Metadata = {
 const architecture = [
   {
     title: "Open core (Apache-2.0)",
-    body: "Zero-dependency CLI (kestrel asap, optimize, and certify) that benchmarks public Ollama, vLLM, and SGLang stacks on your traffic and emits self-contained HTML accuracy certificates.",
+    body: "One-line appliance install (install.sh / install.ps1) with kestrel serve, up, doctor, recommend, key, api expose, metrics, asap, and certify — serving unmodified checkpoints behind OpenAI + native Anthropic /v1/messages APIs.",
   },
   {
     title: "Subquadratizer (Kestrel Frontier)",
@@ -51,7 +51,7 @@ const architecture = [
   },
   {
     title: "Zero weight changes",
-    body: "No fine-tuning, no model surgery, and no cloud telemetry. Kestrel runs locally on your GPUs and leaves your weights untouched.",
+    body: "Permanent Zero Weight Mutation invariant: no load-time quantization, no pruning, no model surgery, and no cloud telemetry. Kestrel serves exact unmodified upstream checkpoints on your hardware.",
   },
 ];
@@ -141,11 +141,13 @@ export default function KestrelPage() {
               <h2 id="arch-title" className="h2">
                 One CLI from local baselines to frontier clusters.
               </h2>
               <div className="stack">
                 <p className="body-lg">
-                  Install the open-source Kestrel CLI (<code>pip install openkestrel</code>)
-                  to benchmark and certify stock serving settings in minutes.
-                  When you license Kestrel Frontier, the exact same commands
-                  unlock our lab&apos;s compiled long-context primitives.
+                  Install the open-source Kestrel appliance in one command
+                  (<code>curl -fsSL https://raw.githubusercontent.com/llocuscompany/openkestrel/main/install.sh | sh</code>)
+                  — zero host Python, conda, or CUDA toolkit required — then run{" "}
+                  <code>kestrel serve &lt;model&gt;</code> for OpenAI + native
+                  Anthropic <code>/v1/messages</code> serving with prefix-aware routing,
+                  salted API keys, and watchdog recovery.
                 </p>
                 <a
                   href={openkestrelHref}
```

## Verified `v0.3.0` Capability & Benchmark Publication Gate

- **Verified capabilities safe for public copy:**
  - Zero-dependency blank-box install (`install.sh` / `install.ps1`), `kestrel serve`, `kestrel up`, `kestrel doctor`, `kestrel recommend`, `kestrel key`, `kestrel api expose`, `kestrel metrics`, `kestrel asap`, `kestrel optimize`, and `kestrel certify`.
  - Native OpenAI (`/v1/chat/completions`, `/v1/models`) + Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) gateway (`MultiGpuGateway`) with `PASTree` / `PrefixAwareRouter` multi-replica prefix-affinity routing, salted PBKDF2-HMAC-SHA256 API keys, and worker crash-recovery watchdog.
  - Permanent **Zero Weight Mutation** invariant (`weight_mutation: "none (unmodified)"`): unmodified upstream checkpoints only.
- **Public performance table gate (strict):**
  - Do **not** publish legacy pre-`2026-11-15` models (`Qwen3`, `Qwen2.5`, `Llama-3.3`, `SmolLM2`) in any public benchmark table.
  - Multi-replica `2x H100` `PASTree` vs `Round-Robin` numbers on `Qwen/Qwen4-35B-A3B-FP8` (`hf_created_at: 2026-12-03T02:46:44.000Z`, `hf_commit_sha: 96ea0a8503cae69ab63ba4710bce595e50d2998e`) are **pending** a single post-JIT-cache rerun of `benchmarks/modal_pastree_fleet_2xh100.py` (previous run halted cleanly at `$0.7043 / $0.80` budget cap during cold FlashInfer SM90a GDN JIT compilation; see `docs/pastree_fleet_2xh100_raw.json`). Leave `2x H100` fleet speedup numbers unpublished until verified end-to-end JSON receipts are committed.
