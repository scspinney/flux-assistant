# trace_utils/viewer.py
from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse
import json
import time

def register_trace_routes(app, trace_store):
    router = APIRouter()

    # ------------------------------------------------------------
    # /trace/{id}
    # ------------------------------------------------------------
    @router.get("/trace/{request_id}")
    def trace_endpoint(request_id: str):
        trace = trace_store.get(request_id)
        if trace is None:
            return JSONResponse({"error": "trace not found"}, status_code=404)
        try:
            safe = json.loads(json.dumps(trace))
        except Exception:
            safe = {"error": "failed to serialize"}
        return safe

    # ------------------------------------------------------------
    # /trace  index
    # ------------------------------------------------------------
    @router.get("/trace")
    def trace_list():
        ids = list(trace_store.keys())
        ids_sorted = sorted(
            ids,
            key=lambda rid: trace_store[rid][0]["ts"] if trace_store[rid] else 0,
            reverse=True
        )
        rows = []
        for rid in ids_sorted:
            ts = trace_store[rid][0]["ts"]
            ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
            rows.append(f"""
            <tr>
                <td><code>{rid}</code></td>
                <td>{ts_str}</td>
                <td><a href="/trace/view/{rid}" style="color:#4aa3ff;">Open</a></td>
            </tr>
            """)

        html = f"""
        <html>
        <head>
        <title>Trace Sessions</title>
        <style>
            body {{
                font-family: Inter, sans-serif;
                background: #111;
                color: #eee;
                padding: 30px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
            }}
            th, td {{
                padding: 10px;
                border-bottom: 1px solid #333;
            }}
            code {{ color:#9cf; }}
        </style>
        </head>
        <body>
            <h2>Trace Sessions</h2>
            <table>
                <tr><th>ID</th><th>Start</th><th></th></tr>
                {''.join(rows)}
            </table>
        </body>
        </html>
        """
        return HTMLResponse(html)

    # ------------------------------------------------------------
    # /trace/view/{id}
    # ------------------------------------------------------------
    @router.get("/trace/view/{request_id}")
    def trace_viewer(request_id: str):
        trace = trace_store.get(request_id)
        if trace is None:
            return HTMLResponse("<h2>No trace found</h2>", status_code=404)

        def badge_color(event):
            e = event.lower()
            if "error" in e: return "#e74c3c"
            if "openai" in e: return "#1abc9c"
            if "tool" in e: return "#3498db"
            if "stage2" in e: return "#f1c40f"
            return "#bdc3c7"

        nav_items = []
        events_html = []

        for idx, ev in enumerate(trace):
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ev["ts"]))
            event = ev.get("event", "unknown")
            color = badge_color(event)
            ev_json = json.dumps(ev, indent=2, ensure_ascii=False)

            nav_items.append(f"""
            <div class="nav-item" onclick="scrollToEvent('ev-{idx}')">
                <span class="dot" style="background:{color};"></span>
                {event}
            </div>
            """)

            events_html.append(f"""
            <div class="event" id="ev-{idx}">
                <div class="ev-header">
                    <span>{ts}</span>
                    <span class="badge" style="background:{color};">{event}</span>
                </div>
                <pre class="json">{ev_json}</pre>
            </div>
            """)

        html = f"""
        <html>
        <head>
        <title>Trace {request_id}</title>
        <meta name="viewport" content="width=device-width">

        <style>
            body {{
                margin:0; display:flex;
                background:#111; color:#eee;
                font-family: Inter, sans-serif;
            }}

            #sidebar {{
                width:240px; padding:20px;
                background:#181818; border-right:1px solid #333;
                overflow-y:auto; height:100vh;
            }}

            .nav-item {{
                padding:6px; cursor:pointer; display:flex; gap:8px;
                align-items:center; border-radius:4px;
            }}
            .nav-item:hover {{ background:#262626; }}

            .dot {{
                width:10px; height:10px; border-radius:50%;
                display:inline-block;
            }}

            #content {{
                flex:1; padding:30px; overflow-y:auto;
            }}

            .event {{
                background:#141414; border:1px solid #333;
                padding:15px; border-radius:8px; margin-bottom:20px;
            }}

            .ev-header {{
                display:flex; justify-content:space-between;
                margin-bottom:10px; font-size:14px;
            }}

            .badge {{
                padding:3px 8px; border-radius:4px;
                font-size:12px; color:#000;
            }}

            pre.json {{
                font-family: Menlo, Consolas, monospace;
                font-size:13px; white-space:pre;
                background:#0a0a0a; padding:10px;
                border-radius:6px;
                overflow-x:auto;
            }}
        </style>

        <script>
        function scrollToEvent(id) {{
            document.getElementById(id).scrollIntoView({{behavior:"smooth"}});
        }}
        </script>

        </head>

        <body>
            <div id="sidebar">
                <h3>Timeline</h3>
                {''.join(nav_items)}
            </div>

            <div id="content">
                <h2>Trace <code>{request_id}</code></h2>
                {''.join(events_html)}
            </div>
        </body>
        </html>
        """

        return HTMLResponse(html)

    app.include_router(router)
