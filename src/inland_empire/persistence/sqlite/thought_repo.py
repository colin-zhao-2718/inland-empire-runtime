
from .profile_repo import get_user_profile, update_user_thoughts


def remove_thought(user_id: str, thought_name: str) -> bool:
    profile = get_user_profile(user_id)
    if not profile or not profile.thoughts:
        return False
    thoughts = profile.thoughts
    original_len = len(thoughts)
    thoughts = [t for t in thoughts if t.name != thought_name]
    if len(thoughts) < original_len:
        update_user_thoughts(user_id, thoughts)
        return True
    return False
