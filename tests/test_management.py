from dataclasses import replace

import pytest
from openpyxl import Workbook

from src.authentication.auth_service import AuthService
from src.management.inventory_service import InventoryService
from src.management.storage import Database
from src.management.weapon import Weapon
from src.management.weapon_service import WeaponService
from src.services.history_service import HistoryService


def write_workbook(path, *, extended=False):
    workbook = Workbook()
    assert workbook.active is not None
    workbook.active.append(("Number", "Name", "Damage", "FiringMode", "弹夹容量", "弹夹数量", "枪内剩余子弹数量"))
    workbook.active.append((1, "M416", 40, "{single, auto}", 30, 3, 1))
    workbook.active.append((2, "98K", 79, "{single}", 5, 5, 5))
    if extended:
        workbook.active["H1"] = "游戏类别"
        workbook.active["I1"] = "射速（发/分钟）"
        workbook.active["H2"] = workbook.active["H3"] = "PUBG"
        workbook.active["I2"] = 700
        workbook.active["I3"] = 39
    workbook.save(path)
    workbook.close()
    return path


@pytest.fixture
def services(tmp_path):
    path = tmp_path / "app.sqlite3"
    db = Database(path)
    return db, AuthService(db), WeaponService(db), InventoryService(db), HistoryService(db)


def test_password_hash_duplicate_and_login(services):
    db, auth, *_ = services
    player = auth.register("Student42", "training-password")
    assert auth.login("student42", "training-password") == player
    with pytest.raises(ValueError, match="已注册"):
        auth.register("Ｓtudent42", "another-password")
    with pytest.raises(ValueError, match="账号或密码错误"):
        auth.login("Student42", "incorrect")
    with db.connect() as connection:
        digest = connection.execute("SELECT password_hash FROM users").fetchone()[0]
    assert digest.startswith("$argon2id$")
    assert "training-password" not in digest


def test_catalog_crud_import_and_filters(services, tmp_path):
    _, _, weapons, *_ = services
    workbook = write_workbook(tmp_path / "Arms.xlsx")
    assert weapons.seed(workbook) == 2
    seeded = weapons.match("m4")
    assert seeded.name == "M416"
    assert seeded.damage == 40 and seeded.fire_rate is None
    saved = weapons.save(Weapon("课程补充项", "练习类别", 25, 360, audio_label="example"))
    weapons.save(Weapon("课程演示项", "其他类别", 42, 240))
    assert [row.name for row in weapons.list("课程", "练习类别", "damage")] == [saved.name]
    assert [row.name for row in weapons.list(sort="fire_rate")][:2] == ["课程补充项", "课程演示项"]
    assert [row.name for row in weapons.list(sort="damage")][0] == "98K"
    changed = weapons.save(replace(seeded, name="M416 课程记录", category="练习类别"))
    assert weapons.match("m4") == changed
    assert weapons.match("nogun") is None
    weapons.delete(saved.id)
    assert weapons.get(saved.id) is None
    weapons.delete(changed.id)
    assert weapons.seed(workbook) == 0
    assert weapons.match("m4") is None


def test_upgrade_arms_once_preserves_user_changes(services, tmp_path):
    _, auth, weapons, inventory, _ = services
    path = write_workbook(tmp_path / "Arms.xlsx")
    weapons.seed(path)
    player = auth.register("demo", "example-pass-one")
    original = weapons.match("m4")
    inventory.add(player, original.id)
    weapons.save(replace(original, damage=52, category="已有类别"))
    weapons.delete(weapons.match("kar").id)
    write_workbook(path, extended=True)
    assert weapons.seed(path) == 0
    assert weapons.list() == [replace(original, damage=52, category="已有类别", fire_rate=700)]
    assert inventory.holding(player, original.id).remaining == 91
    weapons.save(original)
    weapons.seed(path)
    assert weapons.list() == [original]


def test_numeric_order_ties_and_missing_values(services):
    _, _, weapons, *_ = services
    for name, rate in (("D", None), ("C", 1000), ("B", 99), ("A", 99), ("E", 0)):
        weapons.save(Weapon(name, damage=rate, fire_rate=rate))
    for field in ("damage", "fire_rate"):
        for direction, expected in (("asc", "EABCD"), ("desc", "CABED")):
            rows = weapons.list(sort=field, direction=direction)
            assert "".join(row.name for row in rows) == expected
    with pytest.raises(ValueError):
        weapons.list(direction="invalid")


def test_isolated_inventory_history_and_reopen(services, tmp_path):
    db, auth, weapons, inventory, history = services
    first = auth.register("first", "example-pass-one")
    second = auth.register("second", "example-pass-two")
    weapon = weapons.save(Weapon("课程演示项", magazine_capacity=25, default_magazines=1, default_loaded=3))
    inventory.add(first, weapon.id)
    assert inventory.holding(first, weapon.id).remaining == 28
    assert inventory.holding(second, weapon.id) is None
    for invalid in (-1, 1.4, "12", 26):
        with pytest.raises(ValueError):
            inventory.set_ammo(first, weapon.id, 2, invalid)
    inventory.set_ammo(first, weapon.id, 2, 9)
    with pytest.raises(ValueError, match="不符合"):
        weapons.save(replace(weapon, magazine_capacity=8, default_loaded=0))
    history.record(first, tmp_path / "course.mp3", "knn", {
        "label": "ak", "score": 0.7, "score_type": "未校准分数", "distance": "100m",
    }, weapon, inventory.holding(first, weapon.id))
    assert not history.query(second)
    assert not history.query(first, search="other")
    assert not history.query(first, search="course", model="svm")
    assert history.query(first, search="COURSE", model="knn")[0]["ammo_remaining"] == 59
    reopened = Database(db.path)
    assert AuthService(reopened).login("first", "example-pass-one") == first
    assert InventoryService(reopened).holding(first, weapon.id).remaining == 59
    assert HistoryService(reopened).summary(first) == {"total": 1, "matched": 1, "labels": {"ak": 1}, "models": {"knn": 1}}
    weapons.delete(weapon.id)
    assert inventory.list(first) == []
    assert history.query(first)[0]["weapon_name"] == weapon.name
