
from pathlib import Path
from io import BytesIO
from datetime import datetime
import base64
import html


class HTMLReport:
    """Collect experiment figures and console output into an HTML report."""

    def __init__(self, title="PhD Graph Experiment Report"):
        self.title = title
        self.figures = []
        self.console_output = ""

    def add_figure(self, fig, title):
        """Capture a Matplotlib figure as an embedded PNG."""

        buffer = BytesIO()

        fig.savefig(
            buffer,
            format="png",
            dpi=180,
            bbox_inches="tight"
        )

        image_data = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        self.figures.append({
            "title": title,
            "image": image_data
        })

    def set_console_output(self, output):
        """Store captured console output."""
        self.console_output = output

    def save(self, output_path):
        """Generate and save the standalone HTML report."""

        figures_html = ""

        for figure in self.figures:
            figures_html += f"""
            <section>
                <h2>{html.escape(figure['title'])}</h2>
                <img src="data:image/png;base64,{figure['image']}">
            </section>
            """

        report = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>{html.escape(self.title)}</title>

            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 40px;
                    background: #f7f7f7;
                    color: #222;
                }}

                h1 {{
                    border-bottom: 2px solid #444;
                    padding-bottom: 10px;
                }}

                section {{
                    background: white;
                    padding: 20px;
                    margin-bottom: 30px;
                    border-radius: 8px;
                }}

                img {{
                    max-width: 100%;
                    height: auto;
                }}

                pre {{
                    background: #222;
                    color: #eee;
                    padding: 20px;
                    overflow-x: auto;
                    white-space: pre-wrap;
                    border-radius: 5px;
                }}

                .date {{
                    color: #666;
                }}
            </style>
        </head>

        <body>
            <h1>{html.escape(self.title)}</h1>

            <p class="date">
                Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            </p>

            {figures_html}

            <section>
                <h2>Console Output</h2>
                <pre>{html.escape(self.console_output)}</pre>
            </section>
        </body>
        </html>
        """

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")

        return output_path
