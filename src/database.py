from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from src.auth import generate_temporary_password, hash_password, verify_password


class DatabaseClient:
    def __init__(self) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.state_path = self.base_dir / "data" / "app_state.json"
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.mongo_client = None
        self.db = None
        self.storage_mode = "Local JSON"
        self._connect()

    def _connect(self) -> None:
        mongo_uri = os.getenv("MONGO_URI", "").strip()
        db_name = os.getenv("MONGO_DB_NAME", "cardio_ai_prevent").strip()
        if not mongo_uri:
            return
        try:
            self.mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2500)
            self.mongo_client.admin.command("ping")
            self.db = self.mongo_client[db_name]
            self.storage_mode = "MongoDB"
        except PyMongoError:
            self.mongo_client = None
            self.db = None
            self.storage_mode = "Local JSON"

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"users": [], "assessments": [], "messages": []}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def create_user(self, profile: dict[str, Any]) -> dict[str, Any]:
        email = profile.get("email", "").strip().lower()
        if not email:
            return {"ok": False, "message": "Email is required."}
        if self.find_user_by_email(email):
            return {"ok": False, "message": "An account with this email already exists."}
        password = profile.get("password", "").strip() or generate_temporary_password()
        if len(password) < 6:
            return {"ok": False, "message": "Password must be at least 6 characters long."}
        user = {
            "user_id": str(uuid4()),
            "full_name": profile.get("full_name", "").strip() or "New User",
            "email": email,
            "phone": profile.get("phone", "").strip(),
            "age": int(profile.get("age", 35)),
            "goal": "Preventive care",
            "profile_picture": profile.get("profile_picture", ""),
            "created_at": datetime.now().isoformat(),
            "password_hash": hash_password(password),
        }
        if self.db is not None:
            self.db.users.insert_one(user)
        else:
            state = self._load_state()
            state["users"].append(user)
            self._save_state(state)
        return {"ok": True, "password": password}

    def find_user_by_email(self, email: str) -> dict[str, Any] | None:
        if self.db is not None:
            return self.db.users.find_one({"email": email}, {"_id": 0})
        state = self._load_state()
        return next((item for item in state["users"] if item["email"] == email), None)

    def authenticate_user(self, email: str, password: str) -> dict[str, Any] | None:
        user = self.find_user_by_email(email)
        if not user:
            return None
        return user if verify_password(password, user["password_hash"]) else None

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        if self.db is not None:
            return self.db.users.find_one({"user_id": user_id}, {"_id": 0})
        state = self._load_state()
        return next((item for item in state["users"] if item["user_id"] == user_id), None)

    def update_user_profile(self, user_id: str, payload: dict[str, Any]) -> None:
        updates = {
            "full_name": payload.get("full_name", "").strip(),
            "phone": payload.get("phone", "").strip(),
            "age": int(payload.get("age", 35)),
            "goal": payload.get("goal", "Preventive care"),
        }
        if "profile_picture" in payload:
            updates["profile_picture"] = payload.get("profile_picture", "")
        new_password = payload.get("new_password", "").strip()
        if new_password:
            updates["password_hash"] = hash_password(new_password)
        if self.db is not None:
            self.db.users.update_one({"user_id": user_id}, {"$set": updates})
            return
        state = self._load_state()
        for user in state["users"]:
            if user["user_id"] == user_id:
                user.update(updates)
                break
        self._save_state(state)

    def add_assessment(self, user_id: str, assessment: dict[str, Any]) -> None:
        record = {
            "assessment_id": str(uuid4()),
            "user_id": user_id,
            "created_at": datetime.now().isoformat(),
            **assessment,
        }
        if self.db is not None:
            self.db.assessments.insert_one(record)
            return
        state = self._load_state()
        state["assessments"].append(record)
        self._save_state(state)

    def list_assessments(self, user_id: str) -> list[dict[str, Any]]:
        if self.db is not None:
            return list(self.db.assessments.find({"user_id": user_id}, {"_id": 0}).sort("created_at", 1))
        state = self._load_state()
        return sorted(
            [item for item in state["assessments"] if item["user_id"] == user_id],
            key=lambda item: item["created_at"],
        )

    def get_due_reminder(self, user_id: str) -> dict[str, Any]:
        assessments = self.list_assessments(user_id)
        if not assessments:
            recommended_date = date.today().isoformat()
            return {
                "due": True,
                "message": "No monthly report found yet. Your first heart checkup review is due now.",
                "recommended_date": recommended_date,
            }
        last_date = datetime.fromisoformat(assessments[-1]["created_at"]).date()
        recommended_date = last_date + timedelta(days=30)
        due = date.today() >= recommended_date
        message = (
            f"Monthly heart checkup due. Recommended follow-up date: {recommended_date.isoformat()}."
            if due
            else f"Next monthly follow-up is scheduled for {recommended_date.isoformat()}."
        )
        return {"due": due, "message": message, "recommended_date": recommended_date.isoformat()}

    def save_message(self, user_id: str, message: str) -> None:
        record = {
            "message_id": str(uuid4()),
            "user_id": user_id,
            "message": message,
            "created_at": datetime.now().isoformat(),
        }
        if self.db is not None:
            self.db.messages.insert_one(record)
            return
        state = self._load_state()
        state["messages"].append(record)
        self._save_state(state)

    def list_messages(self, user_id: str) -> list[dict[str, Any]]:
        if self.db is not None:
            return list(self.db.messages.find({"user_id": user_id}, {"_id": 0}).sort("created_at", -1))
        state = self._load_state()
        return sorted(
            [item for item in state["messages"] if item["user_id"] == user_id],
            key=lambda item: item["created_at"],
            reverse=True,
        )
