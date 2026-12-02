from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

USERNAME_PATTERN = r"^[a-zA-Z0-9_]{3,20}$"


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120,
                      description="Must match the sender name exactly as it appears in the WhatsApp export.")
    username: str = Field(..., pattern=USERNAME_PATTERN)
    email: str = Field(..., max_length=254)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    name: str
    email: str
    username: str | None = None


class MeResponse(BaseModel):
    name: str
    username: str | None
    email: str
    ai_mode: bool
    persona_status: str          # none|training|ready|error
    pairs_trained: int = 0


class MeUpdate(BaseModel):
    username: str | None = Field(None, pattern=USERNAME_PATTERN)
    name: str | None = Field(None, min_length=1, max_length=120)
    ai_mode: bool | None = None


class UserCard(BaseModel):
    username: str
    name: str
    relation: str                 # none|friends|requested|incoming
    request_id: int | None = None


class FriendRequestCreate(BaseModel):
    username: str = Field(..., pattern=USERNAME_PATTERN)


class FriendRequestOut(BaseModel):
    id: int
    username: str
    name: str
    created_at: datetime | None


class RequestsResponse(BaseModel):
    incoming: list[FriendRequestOut]
    outgoing: list[FriendRequestOut]


class ChatSummary(BaseModel):
    username: str
    name: str
    ai_mode: bool
    last_text: str | None = None
    last_at: datetime | None = None
    last_from_me: bool = False
    unread: int = 0


class MessageOut(BaseModel):
    id: int
    from_me: bool
    text: str
    is_ai: bool
    created_at: datetime | None


class SendMessage(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class HistoryItem(BaseModel):
    role: Literal["them", "you"]      # them = the friend (you, testing), you = your Dopel
    text: str = Field(..., max_length=2000)


class TestChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[HistoryItem] = Field(default_factory=list, max_length=30)


class PersonaStatusResponse(BaseModel):
    status: str
    pairs_trained: int = 0
    contacts: list[str] = []
    error_message: str | None = None
