import os
import json
import tempfile
from io import BytesIO
from flask import Flask, render_template, request, jsonify, send_file
from groq import Groq
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

app = Flask(__name__)

# Hardcoded Groq API key as per user's prompt
GROQ_API_KEY = "GROQ_API_KEY"
groq_client = Groq(api_key=GROQ_API_KEY)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "audio_file" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    
    audio_file = request.files["audio_file"]
    if audio_file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    # Save to a temporary file for Groq API
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1]) as temp_audio:
        audio_file.save(temp_audio.name)
        temp_audio_path = temp_audio.name

    try:
        # Step 1: Transcribe the audio
        with open(temp_audio_path, "rb") as file:
            transcription = groq_client.audio.transcriptions.create(
                file=(audio_file.filename, file.read()),
                model="whisper-large-v3",
                response_format="text"
            )
        
        transcript_text = transcription

        # Step 2: Summarize and Extract Action Items using Llama 3.3
        prompt = f"""
        Analyze the following meeting transcript and output a JSON object containing exactly the following keys:
        1. "overall_summary": A concise paragraph summarizing the overall meeting.
        2. "key_phases": An array of objects, where each object has "topic" (the subject or phase) and "description" (details of what was discussed).
        3. "action_items": An array of objects, where each object has "assignee" (person responsible, or "Unassigned"), "task" (the action item description), and "deadline" (due date/time, or "Not specified").

        Ensure the output is valid JSON.

        Transcript:
        {transcript_text}
        """

        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a professional AI assistant that extracts meeting summaries into strict JSON format."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )

        response_content = completion.choices[0].message.content
        summary_data = json.loads(response_content)
        summary_data["transcript"] = transcript_text # Include transcript to show in UI

        return jsonify(summary_data)

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        # Cleanup temp file
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

@app.route("/download-pdf", methods=["POST"])
def download_pdf():
    data = request.json
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    # Create PDF in memory
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=20
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=10,
        spaceBefore=15
    )
    normal_style = styles['Normal']
    normal_style.fontSize = 11
    normal_style.spaceAfter = 8
    
    story = []
    
    # Title
    story.append(Paragraph("MeetBrief-AI Executive Summary", title_style))
    story.append(Spacer(1, 12))
    
    # Overall Summary
    story.append(Paragraph("Overall Summary", heading_style))
    story.append(Paragraph(data.get("overall_summary", ""), normal_style))
    story.append(Spacer(1, 12))
    
    # Key Phases
    if data.get("key_phases"):
        story.append(Paragraph("Key Phases", heading_style))
        for phase in data["key_phases"]:
            story.append(Paragraph(f"<b>{phase.get('topic', 'Topic')}</b>", normal_style))
            story.append(Paragraph(phase.get("description", ""), normal_style))
            story.append(Spacer(1, 6))
        story.append(Spacer(1, 12))
    
    # Action Items
    if data.get("action_items"):
        story.append(Paragraph("Action Items", heading_style))
        for item in data["action_items"]:
            assignee = item.get("assignee", "Unassigned")
            task = item.get("task", "")
            deadline = item.get("deadline", "Not specified")
            bullet_text = f"<b>[{assignee}]</b> {task} <i>(Due: {deadline})</i>"
            story.append(Paragraph(f"• {bullet_text}", normal_style))
    
    doc.build(story)
    buffer.seek(0)
    
    return send_file(
        buffer,
        as_attachment=True,
        download_name="Meeting_Summary.pdf",
        mimetype="application/pdf"
    )

if __name__ == "__main__":
    app.run(debug=True)
