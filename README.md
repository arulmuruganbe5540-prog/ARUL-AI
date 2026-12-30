# ARUL AI — அருள்

A Tamil-first, independently controlled AI platform project.

## Project goals

- Own the application code, data, and deployment configuration.
- Keep model providers replaceable; prefer open-weight and locally runnable models.
- Build the platform in small, verifiable stages.
- Start with a working web control panel, then add backend services and model runtimes.
- Keep this repository separate from TAMILAN CAREERS and TC-NOVA.

## Important reality check

This repository starts as a software project, not a trained foundation model. Training large models and running image/video generation require substantial compute. Free cloud GPU capacity is limited and cannot be promised as unlimited. The initial build will avoid paid AI APIs and will clearly label any feature that is not yet connected to a real engine.

## Initial structure

- `web/` — Tamil-first web interface.
- `docs/` — architecture and implementation notes.
- `backend/` — future self-hostable API services.
- `models/` — model manifests and runtime configuration (not model weights).

## Status

- [x] Repository initialized
- [ ] Web control panel committed
- [ ] Backend foundation
- [ ] Open model runtime integration
- [ ] Knowledge and dataset management
- [ ] Image, video, voice, and coding workflows

## Development principle

No feature is marked complete until it is implemented and tested. No paid API or external AI provider is required by the initial project scaffold.