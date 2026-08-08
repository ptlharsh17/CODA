from flask import Flask, render_template, Response, jsonify

from vision.camera import (
    generate_frames,
    get_status,
    add_space,
    delete_last,
    clear_sentence
)


app = Flask(__name__)


# ======================================================
# HOME
# ======================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ======================================================
# RECOGNITION
# ======================================================

@app.route("/recognition")
def recognition():

    return render_template(
        "recognition.html"
    )


# ======================================================
# VIDEO FEED
# ======================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ======================================================
# AI STATUS
# ======================================================

@app.route("/api/status")
def api_status():

    return jsonify(
        get_status()
    )


# ======================================================
# SPACE
# ======================================================

@app.route("/api/space", methods=["POST"])
def api_space():

    add_space()

    return jsonify(
        {"success": True}
    )


# ======================================================
# DELETE
# ======================================================

@app.route("/api/delete", methods=["POST"])
def api_delete():

    delete_last()

    return jsonify(
        {"success": True}
    )


# ======================================================
# CLEAR
# ======================================================

@app.route("/api/clear", methods=["POST"])
def api_clear():

    clear_sentence()

    return jsonify(
        {"success": True}
    )


# ======================================================
# START
# ======================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )