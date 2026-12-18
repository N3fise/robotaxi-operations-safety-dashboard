
import plotly.io as pio
import plotly.graph_objects as go


# ==========================================
# COLOR SYSTEM
# ==========================================

PRIMARY = "#0D9488"
SECONDARY = "#60A5FA"
HEADING = "#1E3A5F"
TEXT = "#475569"
GRID = "#E8EEF5"
WHITE = "#FFFFFF"

COLOR_SEQUENCE = [
    "#14B8A6",
    "#60A5FA",
    "#A78BFA",
    "#F59E0B",
    "#34D399",
    "#F472B6",
    "#818CF8",
    "#94A3B8"
]

STATUS_COLORS = {
    "In Service": "#14B8A6",
    "Available": "#60A5FA",
    "Heading to Pickup": "#818CF8",
    "Charging": "#EAB308",
    "Maintenance": "#FB923C",
    "Out of Service": "#EF4444"
}

RISK_COLORS = {
    "Low": "#22C55E",
    "Medium": "#EAB308",
    "High": "#F97316",
    "Critical": "#EF4444",
    "Unknown": "#94A3B8"
}

ZONE_COLORS = {
    "West Bay": "#0D9488",
    "The Pearl": "#60A5FA",
    "Lusail": "#A78BFA",
    "Msheireb": "#F59E0B",
    "Education City": "#34D399"
}

COMPLIANCE_COLORS = {
    "Compliant": "#22C55E",
    "Violation": "#EF4444",
    "Unknown": "#94A3B8",
    "Inside": "#22C55E",
    "Outside": "#EF4444"
}

SEVERITY_COLORS = {
    "No injury reported": "#14B8A6",
    "Minor injury": "#60A5FA",
    "Moderate injury": "#EAB308",
    "Serious injury": "#F97316",
    "Fatal injury": "#DC2626",
    "Unknown": "#94A3B8"
}

BENCHMARK_COLORS = {
    "Waymo IPMM": "#0D9488",
    "Benchmark IPMM": "#94A3B8"
}


# ==========================================
# GLOBAL PLOTLY TEMPLATE
# ==========================================

def initialize_chart_theme():

    template = go.layout.Template()

    template.layout = go.Layout(

        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,

        colorway=COLOR_SEQUENCE,

        font=dict(
            family="Arial, sans-serif",
            size=13,
            color=TEXT
        ),

        title=dict(
            font=dict(
                size=18,
                color=HEADING
            ),
            x=0.03,
            xanchor="left"
        ),

        margin=dict(
            l=65,
            r=30,
            t=75,
            b=75,
            autoexpand=True
        ),

        xaxis=dict(
            showgrid=False,
            zeroline=False,
            automargin=True,
            linecolor=GRID,
            tickfont=dict(size=12),
            title=dict(
                font=dict(size=12),
            standoff=15
            )
        ),

        yaxis=dict(
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            automargin=True,
            tickfont=dict(size=12),
            title=dict(
                font=dict(size=12),
                standoff=15
            )
        ),

        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
            title=dict(font=dict(size=12))
        ),

        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#DCE8F0",
            font=dict(
                size=12,
                color=HEADING
            )
        ),

        bargap=0.30
    )

    template.data.bar = [
        go.Bar(
            marker=dict(
                line=dict(width=0)
            )
        )
    ]

    template.data.scatter = [
        go.Scatter(
            line=dict(width=2.5)
        )
    ]

    pio.templates["robotaxi_light"] = template

    pio.templates.default = "robotaxi_light"


# ==========================================
# INDIVIDUAL CHART FORMATTING
# ==========================================

def style_chart(fig, height=None):

    fig.update_layout(
        template="robotaxi_light"
    )

    if height is not None:
        fig.update_layout(height=height)

    return fig
