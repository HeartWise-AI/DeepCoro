"""Export the DeepCORO AI-vs-human report review projects from Labelbox to ndjson (key read from ~/.labelbox_key)."""
import json, os, sys
import labelbox as lb

PROJECTS = {"review_B_single": "cmr1bom8o015d07wz3z1xh9u6", "review_A_ab": "cmr19qxv50led07z3h07h4za8"}
c = lb.Client(api_key=open(os.path.expanduser("~/.labelbox_key")).read().strip())
os.makedirs("exports", exist_ok=True)
for name, pid in PROJECTS.items():
    p = c.get_project(pid)
    task = p.export(params={"data_row_details": True, "metadata_fields": True, "attachments": True, "project_details": True,
                            "label_details": True, "performance_details": True, "interpolated_frames": False})
    task.wait_till_done()
    if task.has_errors(): print(name, "errors", file=sys.stderr)
    n = 0
    with open(f"exports/{name}.ndjson", "w") as f:
        for row in task.get_buffered_stream(stream_type=lb.StreamType.RESULT):
            f.write(json.dumps(row.json) + "\n"); n += 1
    print(name, p.name, "rows", n)
