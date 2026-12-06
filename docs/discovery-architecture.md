# Off-network creative media discovery (self-contained in PoC).

## Overview

Proof of Creativity owns the full off-network flow:

1. **Discovery scheduler** polls creative media YAML sources (`manual_curated` for localnet E2E).
2. **Discovery worker** enqueues and processes `embed_asset` jobs internally (no HTTP to external discovery service).
3. Embeddings land in pgvector with `corpus_scope=discovered` and `discovery_asset_id` pointing at `discovery_assets`.
4. **Oracle worker** searches platform + discovered corpora, provisions lazy vaults, submits chain transactions.
5. **Social indexer** indexes resulting on-chain PoC events (unchanged).

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `DISCOVERY_ENABLED` | `true` | Enable discovery scheduler |
| `DISCOVERY_EMBED_ENABLED` | `true` | Enqueue embed jobs for creative media |
| `DISCOVERY_SOURCES_CONFIG` | `config/discovery/sources.localnet.yaml` | Source registry |
| `DISCOVERY_POLL_INTERVAL_SECONDS` | `30` | Scheduler poll interval |
| `POC_USE_MANUAL_CURATED` | `1` (localnet) | Gate manual_curated adapter |
| `DISCOVERY_TIKTOK_ENABLED` | `true` | Enable `tiktok` sources |
| `POC_ACTIVE_EMBEDDING_VERSION` | `clip-vit-b32-v1` | Active embedding version for similarity search |

## TikTok sources

`adapter_type: tiktok` sources list TikTok video page URLs (`https://www.tiktok.com/@handle/video/<id>`).
The page URL is the asset key; at embed time the worker resolves the current cover image through
TikTok's public oEmbed endpoint and embeds that frame (the video is not downloaded, and signed CDN
URLs are never stored). The creator handle comes from `creator_tiktok_handle` or the URL path.
`manual_curated` entries can also set `creator_tiktok_handle`. Disable with `DISCOVERY_TIKTOK_ENABLED=0`.

Payouts need no Move changes: on-chain off-network beneficiaries exist only for X, so a TikTok-sourced
match is routed to the wallet that verified that TikTok account with myso-identity-verification
(`GET /verification/tiktok/wallet`, wallet target kind 0). Unverified TikTok creators go to
`needs_review` with `creator_tiktok_handle` on the event.

```yaml
- id: tiktok-curated
  adapter_type: tiktok
  domain: creative
  content_kind: media
  trust_score: 0.8
  enabled: true
  entries:
    - url: https://www.tiktok.com/@creator/video/7301234567890123456
      title: Original clip
```

## Docker services

```bash
docker compose --profile app up --build
```

Runs: `postgres`, `redis`, `api`, `grpc-sync`, `oracle-worker`, `discovery-worker`.

## Hard rules

1. PoC never calls external discovery services.
2. Raw external media is not persisted — temp fetch → embed → delete.
3. Lazy vault provisioning runs only from `oracle_worker` on off-network derivative matches.
4. On-chain Move modules and social indexer handlers are unchanged.
