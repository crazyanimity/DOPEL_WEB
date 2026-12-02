"""
Dopel backend — accounts, friends, 1:1 chat, and Smart Mode Dopels that can reply for you.

Run locally:
    cp .env.example .env      # then fill in real values
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
"""
import os
import json
import time
from datetime import date

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import or_, and_, func, text as sql_text
from sqlalchemy.orm import Session, undefer
from sqlalchemy.exc import IntegrityError

try:
    from slowapi.errors import RateLimitExceeded
except Exception:  # pragma: no cover
    class RateLimitExceeded(Exception):
        detail = "Rate limit exceeded"

from database import get_db, Base, engine, SessionLocal
import models
from models import User, Persona, FriendRequest, Message, AiUsage
from schemas import (
    SignupRequest, LoginRequest, AuthResponse, MeResponse, MeUpdate, UserCard, FriendRequestCreate,
    FriendRequestOut, RequestsResponse, ChatSummary, MessageOut, SendMessage, TestChatRequest,
    PersonaStatusResponse,
)
from auth import hash_password, verify_password, create_access_token, get_current_user
from security import limiter
import ml_engine

DAILY_AI_LIMIT = int(os.getenv("DAILY_AI_LIMIT", "100"))     # AI replies per user per day
AI_REPLY_DELAY = float(os.getenv("AI_REPLY_DELAY", "3"))      # seconds to wait so bursts get one reply
MAX_UPLOAD_BYTES = 10 * 1024 * 1024                            # per training request


# ---------------------------------------------------------------------------
# Startup: create tables, then add columns that older databases are missing.
# ---------------------------------------------------------------------------
Base.metadata.create_all(bind=engine)


def _migrate():
    if engine.dialect.name != "postgresql":
        return
    stmts = [
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS username VARCHAR",
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS ai_mode BOOLEAN NOT NULL DEFAULT FALSE",
        "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_username ON users (username)",
        "ALTER TABLE personas ADD COLUMN IF NOT EXISTS pairs_blob BYTEA",
        # Old personas kept their data on disk, which is gone — ask those users to retrain.
        "UPDATE personas SET status = 'pending' WHERE pairs_blob IS NULL AND status = 'ready'",
    ]
    with engine.begin() as conn:
        for s in stmts:
            conn.execute(sql_text(s))


_migrate()

app = FastAPI(title="Dopel API")
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429,
                        content={"detail": f"Too many attempts — please wait a bit ({exc.detail})."})


@app.middleware("http")
async def catch_unhandled(request: Request, call_next):
    """Turns any crash into a JSON 500. Registered before CORS, so CORS wraps it and the
    browser gets a readable error instead of a misleading CORS failure."""
    try:
        return await call_next(request)
    except Exception:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": "Something went wrong on our side. Please try again."})


ALLOWED_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()] or [
    "http://localhost:5500", "http://127.0.0.1:5500", "http://localhost:3000", "http://127.0.0.1:3000",
]
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _user_by_username(db: Session, username: str) -> User:
    user = db.query(User).filter(User.username == username.lower()).first()
    if not user:
        raise HTTPException(404, "No one with that username.")
    return user


def _are_friends(db: Session, a: str, b: str) -> bool:
    return db.query(FriendRequest).filter(
        FriendRequest.status == "accepted",
        or_(and_(FriendRequest.from_id == a, FriendRequest.to_id == b),
            and_(FriendRequest.from_id == b, FriendRequest.to_id == a)),
    ).first() is not None


def _persona(db: Session, user_id: str, with_blob=False):
    q = db.query(Persona).filter(Persona.user_id == user_id, Persona.plan == "smart")
    if with_blob:
        q = q.options(undefer(Persona.pairs_blob))
    return q.first()


def _persona_state(p) -> str:
    if not p:
        return "none"
    return p.status if p.status in ("training", "ready", "error") else "none"


def _take_ai_quota(db: Session, user_id: str) -> bool:
    today = date.today()
    row = db.query(AiUsage).filter(AiUsage.user_id == user_id, AiUsage.day == today).first()
    if row and row.count >= DAILY_AI_LIMIT:
        return False
    if not row:
        row = AiUsage(user_id=user_id, day=today, count=0)
        db.add(row)
    row.count += 1
    db.commit()
    return True


def _me(db: Session, user: User) -> MeResponse:
    p = _persona(db, user.id)
    return MeResponse(name=user.name, username=user.username, email=user.email, ai_mode=user.ai_mode,
                      persona_status=_persona_state(p), pairs_trained=(p.pairs_trained or 0) if p else 0)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
@app.post("/api/auth/signup", response_model=AuthResponse)
@limiter.limit("5/minute")
def signup(request: Request, body: SignupRequest, db: Session = Depends(get_db)):
    email, username = body.email.strip().lower(), body.username.lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(409, "An account with this email already exists.")
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(409, "That username is taken.")
    user = User(name=body.name.strip(), username=username, email=email,
                password_hash=hash_password(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "That email or username is already in use.")
    db.refresh(user)
    return AuthResponse(access_token=create_access_token(user.id), name=user.name,
                        email=user.email, username=user.username)


@app.post("/api/auth/login", response_model=AuthResponse)
@limiter.limit("10/minute")
def login(request: Request, body: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == body.email.strip().lower()).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Incorrect email or password.")
    return AuthResponse(access_token=create_access_token(user.id), name=user.name,
                        email=user.email, username=user.username)


# ---------------------------------------------------------------------------
# Me
# ---------------------------------------------------------------------------
@app.get("/api/me", response_model=MeResponse)
def get_me(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return _me(db, user)


@app.patch("/api/me", response_model=MeResponse)
@limiter.limit("30/minute")
def update_me(request: Request, body: MeUpdate, db: Session = Depends(get_db),
              user: User = Depends(get_current_user)):
    if body.username is not None:
        uname = body.username.lower()
        taken = db.query(User).filter(User.username == uname, User.id != user.id).first()
        if taken:
            raise HTTPException(409, "That username is taken.")
        user.username = uname
    if body.name is not None:
        user.name = body.name.strip()
    if body.ai_mode is not None:
        if body.ai_mode and _persona_state(_persona(db, user.id)) != "ready":
            raise HTTPException(409, "Train your Dopel in Test Dopel before turning on AI mode.")
        user.ai_mode = body.ai_mode
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "That username is taken.")
    return _me(db, user)


# ---------------------------------------------------------------------------
# People + friend requests
# ---------------------------------------------------------------------------
@app.get("/api/users/search", response_model=list[UserCard])
@limiter.limit("60/minute")
def search_users(request: Request, q: str, db: Session = Depends(get_db),
                 user: User = Depends(get_current_user)):
    q = q.strip().lower().lstrip("@")
    if len(q) < 2 or not all(c.isalnum() or c == "_" for c in q):
        return []
    found = db.query(User).filter(User.username.like(f"{q}%"), User.id != user.id) \
        .order_by(User.username).limit(10).all()
    out = []
    for u in found:
        reqs = db.query(FriendRequest).filter(or_(
            and_(FriendRequest.from_id == user.id, FriendRequest.to_id == u.id),
            and_(FriendRequest.from_id == u.id, FriendRequest.to_id == user.id))).all()
        relation, rid = "none", None
        for r in reqs:
            if r.status == "accepted":
                relation, rid = "friends", r.id
                break
            if r.status == "pending":
                relation = "requested" if r.from_id == user.id else "incoming"
                rid = r.id
        out.append(UserCard(username=u.username, name=u.name, relation=relation, request_id=rid))
    return out


@app.post("/api/friends/requests", response_model=UserCard)
@limiter.limit("30/minute")
def send_request(request: Request, body: FriendRequestCreate, db: Session = Depends(get_db),
                 user: User = Depends(get_current_user)):
    other = _user_by_username(db, body.username)
    if other.id == user.id:
        raise HTTPException(400, "That's you.")
    if _are_friends(db, user.id, other.id):
        return UserCard(username=other.username, name=other.name, relation="friends")

    reverse = db.query(FriendRequest).filter(FriendRequest.from_id == other.id,
                                             FriendRequest.to_id == user.id).first()
    if reverse and reverse.status == "pending":      # they already asked you — just connect
        reverse.status = "accepted"
        db.commit()
        return UserCard(username=other.username, name=other.name, relation="friends", request_id=reverse.id)

    mine = db.query(FriendRequest).filter(FriendRequest.from_id == user.id,
                                          FriendRequest.to_id == other.id).first()
    if mine:
        mine.status = "pending"                       # re-send after a decline
    else:
        mine = FriendRequest(from_id=user.id, to_id=other.id, status="pending")
        db.add(mine)
    db.commit()
    return UserCard(username=other.username, name=other.name, relation="requested", request_id=mine.id)


@app.get("/api/friends/requests", response_model=RequestsResponse)
def list_requests(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    def rows(filter_col, other_col):
        q = db.query(FriendRequest, User).join(User, User.id == other_col) \
            .filter(filter_col == user.id, FriendRequest.status == "pending") \
            .order_by(FriendRequest.created_at.desc())
        return [FriendRequestOut(id=r.id, username=u.username, name=u.name, created_at=r.created_at)
                for r, u in q.all()]
    return RequestsResponse(incoming=rows(FriendRequest.to_id, FriendRequest.from_id),
                            outgoing=rows(FriendRequest.from_id, FriendRequest.to_id))


@app.post("/api/friends/requests/{request_id}/{action}")
def answer_request(request_id: int, action: str, db: Session = Depends(get_db),
                   user: User = Depends(get_current_user)):
    if action not in ("accept", "decline"):
        raise HTTPException(404, "Unknown action.")
    r = db.query(FriendRequest).filter(FriendRequest.id == request_id,
                                       FriendRequest.to_id == user.id).first()
    if not r or r.status != "pending":
        raise HTTPException(404, "Request not found.")
    r.status = "accepted" if action == "accept" else "declined"
    db.commit()
    return {"status": r.status}


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------
@app.get("/api/chats", response_model=list[ChatSummary])
def list_chats(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    links = db.query(FriendRequest).filter(FriendRequest.status == "accepted", or_(
        FriendRequest.from_id == user.id, FriendRequest.to_id == user.id)).all()
    out = []
    for link in links:
        other = db.get(User, link.to_id if link.from_id == user.id else link.from_id)
        if not other:
            continue
        last = db.query(Message).filter(or_(
            and_(Message.sender_id == user.id, Message.recipient_id == other.id),
            and_(Message.sender_id == other.id, Message.recipient_id == user.id),
        )).order_by(Message.id.desc()).first()
        unread = db.query(func.count(Message.id)).filter(
            Message.sender_id == other.id, Message.recipient_id == user.id, Message.read.is_(False)).scalar()
        out.append(ChatSummary(
            username=other.username, name=other.name, ai_mode=other.ai_mode,
            last_text=last.text if last else None, last_at=last.created_at if last else link.created_at,
            last_from_me=bool(last and last.sender_id == user.id), unread=unread or 0))
    out.sort(key=lambda c: c.last_at.timestamp() if c.last_at else 0, reverse=True)
    return out


@app.get("/api/chats/{username}/messages", response_model=list[MessageOut])
def get_messages(username: str, after: int = 0, db: Session = Depends(get_db),
                 user: User = Depends(get_current_user)):
    other = _user_by_username(db, username)
    if not _are_friends(db, user.id, other.id):
        raise HTTPException(403, "You can only chat with people who accepted your request.")
    msgs = db.query(Message).filter(Message.id > after, or_(
        and_(Message.sender_id == user.id, Message.recipient_id == other.id),
        and_(Message.sender_id == other.id, Message.recipient_id == user.id),
    )).order_by(Message.id.desc()).limit(200).all()[::-1]
    db.query(Message).filter(Message.sender_id == other.id, Message.recipient_id == user.id,
                             Message.read.is_(False)).update({"read": True})
    db.commit()
    return [MessageOut(id=m.id, from_me=m.sender_id == user.id, text=m.text, is_ai=m.is_ai,
                       created_at=m.created_at) for m in msgs]


@app.post("/api/chats/{username}/messages", response_model=MessageOut)
@limiter.limit("60/minute")
def send_message(request: Request, username: str, body: SendMessage, background_tasks: BackgroundTasks,
                 db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    other = _user_by_username(db, username)
    if not _are_friends(db, user.id, other.id):
        raise HTTPException(403, "You can only chat with people who accepted your request.")
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Message is empty.")
    msg = Message(sender_id=user.id, recipient_id=other.id, text=text, is_ai=False)
    db.add(msg)
    db.commit()
    db.refresh(msg)
    if other.ai_mode:
        background_tasks.add_task(_ai_reply, msg.id)
    return MessageOut(id=msg.id, from_me=True, text=msg.text, is_ai=False, created_at=msg.created_at)


def _ai_reply(message_id: int):
    """Runs after a human message to someone with AI mode on. Only human messages ever trigger
    this, so two Dopels can never get stuck replying to each other."""
    time.sleep(AI_REPLY_DELAY)
    db = SessionLocal()
    try:
        msg = db.get(Message, message_id)
        if not msg:
            return
        owner = db.get(User, msg.recipient_id)        # the person whose Dopel will answer
        if not owner or not owner.ai_mode:
            return
        # Only answer the newest human message in a burst.
        newest = db.query(Message).filter(Message.sender_id == msg.sender_id,
                                          Message.recipient_id == msg.recipient_id,
                                          Message.is_ai.is_(False)).order_by(Message.id.desc()).first()
        if newest.id != msg.id:
            return
        # Skip if the owner (or their Dopel) already answered since.
        if db.query(Message).filter(Message.sender_id == owner.id, Message.recipient_id == msg.sender_id,
                                    Message.id > msg.id).first():
            return
        persona = _persona(db, owner.id, with_blob=True)
        if _persona_state(persona) != "ready" or not persona.pairs_blob:
            return

        if ml_engine.is_asking_if_ai(msg.text):
            reply = ml_engine.disclosure_reply(owner.name)
        else:
            if not ml_engine.ai_configured() or not _take_ai_quota(db, owner.id):
                return
            recent = db.query(Message).filter(or_(
                and_(Message.sender_id == owner.id, Message.recipient_id == msg.sender_id),
                and_(Message.sender_id == msg.sender_id, Message.recipient_id == owner.id),
            ), Message.id < msg.id).order_by(Message.id.desc()).limit(10).all()[::-1]
            history = [("you" if m.sender_id == owner.id else "them", m.text) for m in recent]
            sender = db.get(User, msg.sender_id)
            reply = ml_engine.reply_smart(persona, owner.name, msg.text, history,
                                          contact=sender.name if sender else None)

        parts = reply if isinstance(reply, list) else [reply]
        for part in parts:                            # each part = its own bubble, like real bursts
            db.add(Message(sender_id=owner.id, recipient_id=msg.sender_id, text=part[:2000], is_ai=True))
        db.commit()
    except HTTPException as e:
        print(f"[ai_reply] skipped: {e.detail}")
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Test Dopel: train on WhatsApp exports, then chat with your own Dopel
# ---------------------------------------------------------------------------
def _run_training(user_id: str, files: list, your_name: str):
    db = SessionLocal()
    persona = None
    try:
        persona = _persona(db, user_id)
        data, contacts = ml_engine.parse_and_pair_uploads(files, your_name)
        persona.pairs_blob = ml_engine.pack_data(data)
        persona.pairs_trained = len(data["pairs"])
        persona.contacts = json.dumps(sorted(contacts))
        persona.error_message = None
        persona.status = "ready"
        db.commit()
    except HTTPException as e:
        db.rollback()
        if persona:
            persona.status, persona.error_message = "error", e.detail
            db.commit()
    except Exception:
        import traceback
        traceback.print_exc()
        db.rollback()
        if persona:
            persona.status, persona.error_message = "error", "Training failed unexpectedly. Please try again."
            db.commit()
    finally:
        db.close()


@app.post("/api/train", response_model=PersonaStatusResponse)
@limiter.limit("10/hour")
async def train(request: Request, background_tasks: BackgroundTasks,
                files: list[UploadFile] = File(...), export_name: str | None = Form(None),
                db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if not files:
        raise HTTPException(400, "Upload at least one .txt chat export.")
    file_tuples, total = [], 0
    for f in files[:20]:
        data = await f.read()
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Those files are too big together — keep it under 10 MB.")
        file_tuples.append((f.filename, data))

    your_name = (export_name or "").strip()[:120] or user.name
    if your_name != user.name:
        user.name = your_name                         # remember the name that matches their exports

    persona = _persona(db, user.id)
    if not persona:
        persona = Persona(user_id=user.id, plan="smart")
        db.add(persona)
    persona.status, persona.error_message = "training", None
    db.commit()

    background_tasks.add_task(_run_training, user.id, file_tuples, your_name)
    return PersonaStatusResponse(status="training")


@app.get("/api/persona/status", response_model=PersonaStatusResponse)
def persona_status(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    p = _persona(db, user.id)
    state = _persona_state(p)
    return PersonaStatusResponse(
        status=state, pairs_trained=(p.pairs_trained or 0) if p else 0,
        contacts=json.loads(p.contacts) if p and p.contacts and state == "ready" else [],
        error_message=p.error_message if p and state == "error" else None)


@app.post("/api/test-chat")
@limiter.limit("30/minute")
def test_chat(request: Request, body: TestChatRequest, db: Session = Depends(get_db),
              user: User = Depends(get_current_user)):
    persona = _persona(db, user.id, with_blob=True)
    if _persona_state(persona) != "ready" or not persona.pairs_blob:
        raise HTTPException(409, "Train your Dopel first — upload your WhatsApp exports above.")
    if ml_engine.is_asking_if_ai(body.message):
        text = ml_engine.disclosure_reply(user.name)
        return {"reply": text, "parts": [text]}
    if not ml_engine.ai_configured():
        raise HTTPException(503, "AI replies aren't switched on yet — the server has no Anthropic API key.")
    if not _take_ai_quota(db, user.id):
        raise HTTPException(429, f"Daily limit of {DAILY_AI_LIMIT} AI replies reached. Try again tomorrow.")
    history = [(h.role, h.text) for h in body.history[-12:]]
    parts = ml_engine.reply_smart(persona, user.name, body.message, history)
    return {"reply": "\n".join(parts), "parts": parts}


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/api/health")
@app.get("/health")
def health():
    # RENDER_GIT_COMMIT is set by Render, so this shows exactly which code is running.
    return {"status": "ok", "ai": ml_engine.ai_configured(),
            "commit": (os.getenv("RENDER_GIT_COMMIT") or "local")[:7], "model": ml_engine.ANTHROPIC_MODEL}


@app.get("/")
def root():
    return {"message": "Dopel API is running", "status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
