# `profile/` — Public Developer Profile Template

## Purpose
Holds an example structured JSON profile (`profile.json.example`) describing the repository author's background, skills, and flagship projects (intended as recruiter-facing / portfolio metadata alongside the read-only GitHub MCP Q&A agent in `domains/infrastructure/mcp_github/`).

## File-by-File Breakdown

| File | Format | Role |
| :--- | :--- | :--- |
| `profile.json.example` | JSON template | Template containing `username`, `name`, `role`, `tagline`, `location`, `email`, `availability`, `open_to_work`, `bio`, `skills` (`languages`, `llm_engineering`, `architecture`, `devops`), `highlights`, `projects` (including `llm_fabric_errors`), and `links`. Contains `FILL_ME:` placeholders so no personal contact details are committed. |

## Connections & Data Flow
- **Upstream callers:** Not imported or read programmatically by any Python module in `src/project6_1/` or `scripts/`. Serves as a human-editable template for creating a private `profile.json` or portfolio data file.
- **Downstream targets:** None.

## How to Run
```bash
# Validate JSON syntax of the profile template
uv run python -m json.tool profile/profile.json.example > /dev/null && echo "Valid JSON"
```
