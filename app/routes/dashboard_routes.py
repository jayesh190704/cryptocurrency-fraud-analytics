"""Dashboard routes (HTML shell + JSON stats API)."""

from __future__ import annotations

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.services import dashboard_service
from app.utils.responses import api_success

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.get("/dashboard")
@dashboard_bp.get("/")
@login_required
def index():
    period = request.args.get("period", "month")
    return render_template(
        "dashboard.html",
        stats=dashboard_service.get_dashboard_stats(period, user=current_user),
    )


@dashboard_bp.get("/api/dashboard/stats")
@login_required
def api_stats():
    period = request.args.get("period", "month")
    return api_success(
        dashboard_service.get_dashboard_stats(period, user=current_user)
    )


@dashboard_bp.get("/api/dashboard/activity")
@login_required
def api_activity():
    return api_success(dashboard_service.get_recent_activity())
