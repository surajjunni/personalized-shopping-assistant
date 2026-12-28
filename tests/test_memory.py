import pytest


def view(prefs):
    return {(p.slot, p.value, p.polarity, p.scope) for p in prefs}


def active(memory, category):
    return {(p.slot, p.value, p.polarity) for p in memory.applicable("u", category) if p.polarity != "allow"}


@pytest.mark.spec("MEM-1", "MEM-2")
def test_new_size_supersedes_old(memory):
    old = memory.state("u", "size", "10", "require", scope="group:shoes", evidence="I'm a 10", session_id="s1")
    new = memory.state("u", "size", "11", "require", scope="group:shoes", evidence="now an 11", session_id="s2")
    assert view(memory.current("u")) == {("size", "11", "require", "group:shoes")}
    closed = memory.history("u")[0]
    assert (closed.id, closed.superseded_by, closed.valid_to) == (old.id, new.id, new.valid_from)
    assert (closed.evidence, closed.session_id) == ("I'm a 10", "s1")


@pytest.mark.spec("MEM-2")
def test_long_chain_keeps_exactly_one_current_value(memory):
    for i in range(6, 14):
        memory.state("u", "size", str(i), "require", scope="group:shoes")
    assert [p.value for p in memory.current("u")] == ["13"]


@pytest.mark.spec("MEM-3")
def test_opposite_statement_replaces_but_other_values_stay(memory):
    memory.state("u", "material", "suede", "avoid")
    memory.state("u", "material", "wool", "avoid")
    memory.state("u", "material", "suede", "prefer")
    assert view(memory.current("u")) == {("material", "wool", "avoid", ""), ("material", "suede", "prefer", "")}


@pytest.mark.spec("MEM-4")
def test_as_of(memory):
    a = memory.state("u", "color", "blue", "prefer")
    b = memory.state("u", "color", "blue", "avoid")
    assert [p.polarity for p in memory.as_of("u", a.valid_from)] == ["prefer"]
    assert [p.polarity for p in memory.as_of("u", b.valid_from)] == ["avoid"]


@pytest.mark.spec("MEM-5")
def test_narrowest_scope_wins(memory):
    memory.state("u", "price_max", "100", "require")
    memory.state("u", "price_max", "250", "require", scope="jackets")
    assert active(memory, "jackets") == {("price_max", "250", "require")}
    assert active(memory, "sneakers") == {("price_max", "100", "require")}


@pytest.mark.spec("MEM-5")
def test_shoe_size_does_not_apply_to_jackets(memory):
    memory.state("u", "size", "10", "require", scope="group:shoes")
    assert active(memory, "hiking boots") and not active(memory, "jackets")


@pytest.mark.spec("MEM-6")
def test_broader_statement_closes_narrower(memory):
    memory.state("u", "material", "leather", "prefer", scope="hiking boots")
    memory.state("u", "material", "leather", "avoid")
    assert active(memory, "hiking boots") == {("material", "leather", "avoid")}


@pytest.mark.spec("MEM-10")
def test_exception_keeps_general_rule(memory):
    memory.state("u", "material", "leather", "avoid")
    memory.retract("u", "material", "leather", scope="hiking boots")
    assert active(memory, "hiking boots") == set()
    assert active(memory, "sneakers") == {("material", "leather", "avoid")}


@pytest.mark.spec("MEM-7", "MEM-8")
def test_stop_using_erase_and_isolation(memory):
    for u in ("u", "v"):
        memory.state(u, "color", "blue", "prefer")
    assert memory.retract_all("u") == 1
    assert memory.current("u") == [] and len(memory.history("u")) == 1
    assert memory.erase_user("u") == 1
    assert memory.history("u") == [] and len(memory.current("v")) == 1


@pytest.mark.spec("MEM-9")
def test_only_statements(memory):
    memory.state("u", "brand", "Aerolith", "require", at=1)
    memory.state("u", "brand", "Fennoway", "require", at=2)
    memory.state("u", "brand", "Halcyra", "require", at=2)
    assert {p.value for p in memory.current("u")} == {"Fennoway", "Halcyra"}
