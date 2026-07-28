# Security policy

CUARoll records screenshots, model prompts, typed text, URLs, and environment
metadata. These artifacts may contain credentials or personal information.

- Use only dedicated test accounts and test directories.
- Do not target production systems, payments, real email, or private cloud
  storage.
- Keep model APIs behind a private network or SSH tunnel.
- Never put API keys in task metadata or policy requests.
- Treat every trace as sensitive until redaction has been verified.
- The v0.1 static adapter is dry-run only.

Please report security issues privately to the repository owner rather than
opening a public issue containing sensitive traces.
