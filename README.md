# Dopel — chat app with an AI double

Dopel is a messenger where your **Dopel** (an AI trained on your WhatsApp chats) can reply to friends for you.

## How it works
1. **Sign up** on `index.html` with your name (exactly as it appears in your WhatsApp exports) and a username.
2. **Chats** (`app.html`): add friends by username → they accept → you chat 1:1 like any messenger.
3. **Test Dopel** (`app.html#test`): upload `.txt` WhatsApp exports. Smart Mode turns them into
   "they said → you replied" pairs (stored encrypted in Postgres). Then talk to your Dopel privately.
4. **AI mode**: flip it on and your Dopel answers friends' messages for you, using RAG —
   the 12 most similar past exchanges (matched on letter fragments, so Hinglish spelling variants
   still match), a few random real messages, a style profile and the recent conversation →
   Claude writes a reply in your style, split into separate bubbles when you would send bursts.
   AI replies are marked "✦ Dopel" in the chat.

## Backend (FastAPI, `backend/`)
```bash
cd backend
cp .env.example .env        # fill in real values — see comments in the file
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Tables are created (and older databases upgraded) automatically on startup.

### Environment variables
| Name | Required | What it does |
|---|---|---|
| `DATABASE_URL` | yes | Postgres (Neon). Without it the app falls back to a local SQLite file that is wiped on every Render deploy. |
| `JWT_SECRET` | yes | Signs login sessions. |
| `ENCRYPTION_KEY` | yes | Fernet key for training data. **Never change it** — old Dopels become unreadable. |
| `ANTHROPIC_API_KEY` | for AI | Without it everything works except AI replies. |
| `ANTHROPIC_MODEL` | no | Defaults to `claude-haiku-5-5`. |
| `DAILY_AI_LIMIT` | no | AI replies per user per day (default 100). |
| `CORS_ORIGINS` | yes in prod | e.g. `https://dopelweb.vercel.app` |

## Frontend (`frontend/`)
Plain HTML + Tailwind CDN, no build step. Serve the folder with any static server.
`API_BASE` is picked automatically (localhost → `127.0.0.1:8000`, otherwise the Render API); override it in `config.js`.

## Safety and cost controls
- Passwords hashed with bcrypt; JWT sessions; every endpoint checks the logged-in user.
- Training data is encrypted at rest and lives in Postgres — nothing is written to the server disk.
- AI replies are only triggered by **human** messages, so two Dopels can never loop on each other.
  A burst of messages gets one reply, and the Dopel stays quiet if you've already answered.
- Per-user daily AI cap + per-IP rate limits. Also set a monthly spend limit in the Anthropic Console.
- Someone asking "are you a bot?" always gets an honest answer.
- Chat messages are rendered as text, never HTML.
