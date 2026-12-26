# Agent tools (MCP)

pikapika can run as a Model Context Protocol server, so that an AI agent can use it as a set of tools. For Claude Code:

```
claude mcp add pikapika -- pikapika mcp
```

Other MCP clients start the same command (`pikapika mcp`, speaking JSON-RPC over stdin/stdout).

| Tool | What it does |
|---|---|
| `list_models` | the models pikapika can fit, with their parameters and hard limits |
| `inspect_input` | reads an input file without fitting: model, data sets, parameter counts |
| `get_sharing` | how each parameter of each data set is shared (local, global, a group letter, fixed, with its range); read this before changing the sharing |
| `fit` | global fit of an input file; can change the model (`model`), the sharing (`sharing`) and leave data sets out (`exclude`); returns chi2, the parameters, and warnings to check before trusting them; can save the result, a CSV table and plots |
| `compare` | compares two saved fits of the same data: chi2, number of parameters, AIC, AICc, BIC and, for nested models, an F-test |
| `map_structure` | puts a fitted value of every residue (by default *R*<sub>ex</sub> of the fitted curve) on a PDB structure: the PDB with B-factors and scripts for PyMOL and ChimeraX ([details](structure.md)) |
| `get_set` | one data set of a saved result: parameters and each point with its residual |
| `plot` | plots a saved result: data, fitted curves and residuals (PDF or PNG, or a publication style) |

The tools read and write files on your machine, and what they return goes to the model the agent uses: consider that before
using unpublished data. An existing file is never overwritten unless the call says so.
