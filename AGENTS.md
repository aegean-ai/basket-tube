# Agent Instructions

## Project Context

**BasketTube** is an aegean.ai tech demonstrator for AI-powered basketball game analysis. It combines:

- **Computer vision**: player detection (RF-DETR), segmentation/tracking (SAM2), team classification, jersey OCR, court mapping
- **Speech-to-text**: commentary transcription and semantic parsing
- **Vision-language models**: SmolVLM2, SigLIP for action recognition and play classification

The project has two main surfaces:
1. **Jupyter notebooks** (`notebooks/`), CV pipeline prototyping, runs in a GPU Docker container
2. **Web application**, FastAPI backend (`api/`) + Next.js/shadcn frontend (`frontend/`) for the full interactive experience

## Development Workflow

### Notebooks (GPU)

```bash
docker compose --profile nvidia up -d
# JupyterLab at http://localhost:8888
```

Source notebooks live in `notebooks/`, mounted into the container at `/workspace/notebooks`.

### Backend / Frontend

The FastAPI API (`api/src/`) and Next.js frontend (`frontend/`) are retained from the inherited codebase and will be adapted for BasketTube's needs.

## Key Commands

```bash
# Build and start notebook container
docker compose --profile nvidia build
docker compose --profile nvidia up -d

# View logs
docker compose --profile nvidia logs -f notebook

# Stop
docker compose --profile nvidia down
```

## Environment Setup

Copy `.env.example` to `.env` and set:
- `HF_TOKEN`: Hugging Face API token
- `ROBOFLOW_API_KEY`: Roboflow API key

## Dependencies

Managed via `pyproject.toml` with `uv`. To add a package:
1. Add it to `pyproject.toml`
2. Run `uv lock`
3. Rebuild the Docker image

<!-- BEGIN JIRA INTEGRATION -->
## Issue tracking with Jira

Issues live in Jira, project AURA at https://aegean-ai.atlassian.net. Use the Atlassian
MCP tools (`mcp__plugin_atlassian_atlassian__*`) for all issue work.

- Find work with `searchJiraIssuesUsingJql`, read with `getJiraIssue`, file with
  `createJiraIssue`, comment with `addCommentToJiraIssue`, move with `transitionJiraIssue`.
- Before filing, search for an existing issue covering the same work and update that instead.
- When you discover follow-up work mid-task, file it in Jira and link it to the issue you
  are working on rather than leaving a TODO in the code.
- Jira is the only tracker. Do not create markdown TODO lists or a second tracking system.
- There is no local issue database in this repo. beads and the `bd` CLI are retired: never
  run `bd`, never recreate a `.beads/` directory, and ignore any `.beads-archive.zip`.
<!-- END JIRA INTEGRATION -->

## Session completion

When you finish a chunk of work:

1. File follow-up work in Jira for anything left undone.
2. Run the quality gates if code changed (tests, linters, builds).
3. Update the status of the Jira issues you touched.
4. Leave the work committed or uncommitted according to what the user asked. Do not push on
   your own initiative: the user batches commits deliberately, and several repos protect
   `main` so direct pushes are rejected. Where a repo requires a PR, open one rather than
   pushing to `main`.
5. Hand off: say what is done, what is not, and what the next step is.
