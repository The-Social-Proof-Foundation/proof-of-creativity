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

## Seed corpus (fingerprint-only, review first)

Seed adapters (`openverse`, `wikimedia_commons`, `internet_archive`) list popular
media, keep the top `top_fraction` by each source's own popularity number, and insert rows as
`review_status=pending`. Nothing is downloaded until a row is approved; the worker then fetches
to a temp file, fingerprints it, runs the 24 s slice test (audio and video), and deletes the file.
Example config: `config/discovery/sources.seed.example.yaml`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `SEED_MIN_TRUST_SCORE` | `0.5` | Seed sources below this trust score are not polled |
| `SEED_SLICE_TEST_ENABLED` | `true` | Run the 24 s slice test on seeded audio/video |

Access to `/oracle/admin/seed/*` is by wallet, with no shared key. Each request is signed by the
wallet that holds the on-chain `PoCAdminCap`, and the server checks both the signature and the cap
through GraphQL. Use `scripts/seed_admin.py` to sign and send requests.

### Production seeding

`config/discovery/sources.localnet.yaml` (the default config) enables the seed sources with
`auto_approve: true`, so nothing waits on review. Rows are embedded from one backlog, most popular
first across sources, at the pace of the seed ramp in `seed_import_settings`: `ramp_start` (500)
admissions on day one, `ramp_per_day` (2000) more each day, never past `total_target` (20000). The
ramp admits nothing new while `paused`, or while more than `max_failure_rate` (0.25) of the last 24
hours' embed jobs failed. Each source stops adding rows at its YAML `max_assets` unless staff set
`max_assets_override`, and `queries`/`categories` rotate one per poll cycle so later polls reach new
works. Staff change all of this from DripDrop's platform admin panel (it calls `/oracle/seed/import`).
`scripts/run_discovery_poll_once.py --dry-run` prints what every seed source would keep without
writing or downloading anything.

An embedded seed asset scoring at least `SEED_DUPLICATE_THRESHOLD` (default 0.97) against an
earlier discovered asset is linked to it (`duplicate_of_asset_id`); neither row's creator or rights
change.

### Uploads that match seeded works

A seeded work is not a MediaAsset, so it cannot be a lineage parent by itself. When an upload
matches one at or above the on-chain threshold and no registered asset matches, the oracle first
registers the seeded work as an **anchor** MediaAsset (`corpus_media_id` = the seed's corpus row),
then registers the upload as its derivative. The anchor's author is the approved creator's
beneficiary vault, or the oracle wallet until the creator takes it over through a rights dispute. Open licenses (cc0, pdm, by, by-sa) become royalty-free, irrevocable grants with
credit where the license asks for it; any other license allows only credited, non-commercial
social posts. Anchors commit to the seed record, not file bytes, because raw seed media is never
stored.

### Reposting seeded works (public catalog)

Every reusable seed work (open license, fingerprinted, not a copy) is registered on chain by PoC
itself: each discovery poll queues up to 25 `anchor_seed_asset` oracle jobs per network, most
popular first, unless the import is paused. `GET /oracle/seed/catalog?cursor=&limit=&network=` is
public and read-only: it lists the registered works with their `anchor_asset_id`, title, creator,
license and source page, in `(updated_at, id)` order.

Any platform reposts a work with an ordinary post that lists `anchor_asset_id` in
`create_post(media_asset_ids)`. PoC reads the post from the chain like any other and runs
composition analysis; nothing new is registered for the clip and the poster is never an author.
Platforms need no key or account with PoC.

### Creator vaults

When a source links a work's creator to an X profile (Openverse `creator_url`, a Commons artist
link) and the source is `auto_approve`, the creator is approved with it; a name alone never counts,
and a staff rejection is never overturned. The discovery worker provisions beneficiary vaults for
approved creators every 10 minutes (20 per network per run), and their works' anchors credit the
vault. Everyone else's works are held by the oracle wallet until the creator claims them.

### Import controls

`GET /oracle/admin/seed/import`, `PUT /oracle/admin/seed/import/settings` and
`PUT /oracle/admin/seed/import/sources/{id}` read and edit the ramp, the pause and per-source caps.
Like the other `/oracle/admin/seed` routes they must be signed by the wallet holding `PoCAdminCap`.

A match never pays a seeded work's creator unless that creator was approved: the off-network
escrow path ignores the identity on unapproved seed rows.

Admin routes: list and edit sources, list and approve or reject assets (optionally setting the
creator's X handle), add and approve creators, and `POST /oracle/admin/seed/vaults/provision`,
which creates beneficiary vaults for approved creators. It is safe to rerun.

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
