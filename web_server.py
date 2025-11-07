"""Flask server for running the Platform RL environment in the browser."""

from __future__ import annotations

from typing import Any, Dict

from flask import Flask, jsonify, request, send_from_directory

from env_platform import Platform2DEnv

app = Flask(__name__, static_folder="web_app/static", template_folder="web_app")

env = Platform2DEnv(render_mode=None)
current_obs, current_info = env.reset()


def build_state(obs, info) -> Dict[str, Any]:
    level = env.get_level_snapshot()
    return {
        "observation": obs.tolist(),
        "info": info,
        "level": level,
        "player": {
            "position": [float(env.player_pos[0]), float(env.player_pos[1])],
            "velocity": [float(env.player_vel[0]), float(env.player_vel[1])],
            "health": float(env.player_health),
            "hunger": float(env.player_hunger),
            "risk": float(env.player_risk),
        },
        "action_meanings": env.get_action_meanings(),
    }


@app.route("/")
def index():
    return send_from_directory(app.template_folder, "index.html")


@app.route("/static/<path:filename>")
def static_files(filename: str):
    return send_from_directory(app.static_folder, filename)


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify(build_state(current_obs, current_info))


@app.route("/api/reset", methods=["POST"])
def api_reset():
    global current_obs, current_info
    payload = request.get_json(force=True, silent=True) or {}

    if "level" in payload:
        level_config = payload.get("level")
        env.configure_level(level_config, reset_env=False)

    if "reward_rules" in payload:
        reward_rules = payload.get("reward_rules")
        env.configure_rewards(reward_rules)

    if "theme" in payload:
        theme = payload.get("theme")
        env.configure_theme(theme)

    current_obs, current_info = env.reset()
    return jsonify(build_state(current_obs, current_info))


@app.route("/api/step", methods=["POST"])
def api_step():
    global current_obs, current_info
    payload = request.get_json(force=True, silent=True) or {}
    try:
        action = int(payload.get("action", 0))
    except (TypeError, ValueError):
        action = 0

    obs, reward, terminated, truncated, info = env.step(action)
    current_obs, current_info = obs, info

    response = {
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "state": build_state(obs, info),
    }

    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
