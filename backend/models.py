import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column, String, DateTime, Integer, ForeignKey, Text, Boolean, LargeBinary, Date,
    UniqueConstraint, Index,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship, deferred

from database import Base


def gen_uuid():
    return str(uuid.uuid4())


def utcnow():
    # Naive UTC on purpose: stored as-is whatever the database's timezone setting is,
    # and the frontend reads every timestamp as UTC.
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    name = Column(String, nullable=False)          # exact name used in their WhatsApp exports
    username = Column(String, unique=True, index=True, nullable=True)  # public handle, lowercase
    email = Column(String, unique=True, nullable=False, index=True)
    password_hash = Column(String, nullable=False)
    ai_mode = Column(Boolean, nullable=False, default=False)  # Dopel replies on their behalf
    created_at = Column(DateTime, default=utcnow)

    personas = relationship("Persona", back_populates="user", cascade="all, delete-orphan")


class Persona(Base):
    """One Smart Mode persona per user. The trained data lives in Postgres (encrypted),
    so it survives redeploys — nothing is written to the server's disk."""
    __tablename__ = "personas"

    id = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    user_id = Column(UUID(as_uuid=False), ForeignKey("users.id"), nullable=False, index=True)
    plan = Column(String, nullable=False, default="smart")
    status = Column(String, nullable=False, default="pending")  # pending|training|ready|error
    pairs_trained = Column(Integer, default=0)
    contacts = Column(Text, nullable=True)        # JSON list of contact names it was trained on
    error_message = Column(Text, nullable=True)
    pairs_blob = deferred(Column(LargeBinary, nullable=True))  # Fernet-encrypted JSON of reply pairs
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    user = relationship("User", back_populates="personas")


class FriendRequest(Base):
    """A request from one user to another. status=accepted means they're connected and can chat."""
    __tablename__ = "friend_requests"
    __table_args__ = (UniqueConstraint("from_id", "to_id", name="uq_friend_pair"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    from_id = Column(UUID(as_uuid=False), ForeignKey("users.id"), nullable=False, index=True)
    to_id = Column(UUID(as_uuid=False), ForeignKey("users.id"), nullable=False, index=True)
    status = Column(String, nullable=False, default="pending")  # pending|accepted|declined
    created_at = Column(DateTime, default=utcnow)


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (Index("ix_messages_pair", "sender_id", "recipient_id", "id"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    sender_id = Column(UUID(as_uuid=False), ForeignKey("users.id"), nullable=False)
    recipient_id = Column(UUID(as_uuid=False), ForeignKey("users.id"), nullable=False, index=True)
    text = Column(Text, nullable=False)
    is_ai = Column(Boolean, nullable=False, default=False)  # written by the sender's Dopel
    read = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=utcnow)


class AiUsage(Base):
    """Per-user, per-day count of AI replies — keeps API spend bounded."""
    __tablename__ = "ai_usage"

    user_id = Column(UUID(as_uuid=False), ForeignKey("users.id"), primary_key=True)
    day = Column(Date, primary_key=True)
    count = Column(Integer, nullable=False, default=0)
