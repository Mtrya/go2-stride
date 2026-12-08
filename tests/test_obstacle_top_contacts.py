from types import SimpleNamespace

import numpy as np
import pytest

from go2_stride.mujoco.obstacle_contacts import (
    TopContact,
    TopContactVelocity,
    sample_top_contacts,
    summarize_top_contacts,
)


def test_top_contacts_use_upward_normal_for_either_geom_order():
    def contact(geom, nz, dist=-0.001):
        return SimpleNamespace(geom=geom, frame=(0, 0, nz), dist=dist)

    data = SimpleNamespace(
        contact=[
            contact((0, 1), 1.0),
            contact((1, 0), -1.0),
            contact((0, 2), 0.1),
            contact((0, 2), -1.0),
            contact((0, 2), 1.0, 0.001),
            contact((0, 3), 1.0),
        ],
        geom_xpos=np.array([[0, 0, 0], [0.5, 0.1, 0.2], [0.5, 0, 0.2], [0.5, 0, 0.3]]),
    )
    assert list(sample_top_contacts(data, {1: "FL", 2: "FR"}, {0: "box"}, 3)) == [
        TopContact(3, "FL", "box", 0.5, 0.1),
    ]


def test_top_contact_bouts_track_foot_obstacle_and_gaps():
    samples = [
        TopContact(1, "FL", "box-a", 0.0, 0.0),
        TopContact(1, "FR", "box-a", 0.0, 0.0),
        TopContact(2, "FL", "box-a", 0.03, 0.04),
        TopContact(3, "FL", "box-b", 0.5, 0.0),
        TopContact(4, "FL", "box-a", 0.08, 0.1),
    ]
    report = summarize_top_contacts(samples, 0.02)
    assert report["top_contact_bouts"] == 4
    assert report["repeat_bouts_same_foot_and_obstacle"] == 1
    assert report["total_foot_contact_s"] == pytest.approx(0.10)
    assert report["bouts"][0]["duration_s"] == pytest.approx(0.04)
    assert report["bouts"][0]["foot_center_travel_m"] == pytest.approx(0.05)
    assert report["bouts"][-1]["foot_center_travel_m"] == 0
    assert report["foot_center_motion_intervals"] == 1
    assert report["foot_center_integrated_speed_sq_m2_s"] == pytest.approx(0.125)
    assert report["foot_center_rms_speed_m_s"] == pytest.approx(2.5)
    assert report["bouts"][0]["foot_center_integrated_speed_sq_m2_s"] == pytest.approx(0.125)
    assert summarize_top_contacts(samples[:2], 0.02)["foot_center_rms_speed_m_s"] is None


def test_contact_point_velocity_removes_pure_rolling_from_center_motion(monkeypatch):
    import mujoco

    def object_velocity(_model, _data, _kind, _foot, velocity, local):
        assert local == 0
        velocity[:] = (0.0, 2.0, 0.0, 0.2, 0.3, 0.7)

    monkeypatch.setattr(mujoco, "mj_objectVelocity", object_velocity)
    read = TopContactVelocity.__new__(TopContactVelocity)
    read.model = object()
    read.probe = SimpleNamespace(geom_xpos=np.array([[0.0, 0.0, 0.1]]))
    read.velocity = np.empty(6)
    contact = SimpleNamespace(
        pos=np.zeros(3),
        frame=(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    )
    assert read(contact, 0) == pytest.approx(0.3)


def test_contact_velocity_rms_uses_only_consecutive_intervals():
    samples = [
        TopContact(1, "FL", "box", 0.0, 0.0, 9.0),
        TopContact(2, "FL", "box", 0.0, 0.0, 0.3),
        TopContact(4, "FL", "box", 0.0, 0.0, 9.0),
        TopContact(5, "FL", "box", 0.0, 0.0, 0.4),
    ]
    assert "contact_velocity_intervals" not in summarize_top_contacts(samples, 0.02)
    report = summarize_top_contacts(samples, 0.02, include_contact_velocity=True)
    assert report["contact_velocity_intervals"] == 2
    assert report["contact_tangential_endpoint_rms_m_s"] == pytest.approx((0.25 / 2) ** 0.5)
    empty = summarize_top_contacts([], 0.02, include_contact_velocity=True)
    assert empty["contact_velocity_intervals"] == 0
    assert empty["contact_tangential_endpoint_rms_m_s"] is None
