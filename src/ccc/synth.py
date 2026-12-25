"""ConstraintQA-Syn: programmatic policy documents whose answers hinge on constraints.

Each example is a policy-style document (rules + filler) with one *target*
rule, a question about it, the gold answer, and gold word-level keep labels
(1 = word is needed to answer, 0 = droppable). In-distribution (ID) and
out-of-distribution (OOD) splits use disjoint domains *and* disjoint sentence
templates, so OOD measures generalisation beyond memorised phrasings.
"""
import json
import random
import re

DOMAINS = {
    # ------------------------------------------------------------------ ID
    "hr": dict(
        groups=["full-time employees", "part-time employees", "contractors", "interns", "managers", "remote staff"],
        actions=["carry over unused vacation days", "work from home on Fridays", "claim travel expenses",
                 "use the staff parking lot", "join the pension plan", "request a standing desk"],
        conds=["they are still on probation", "their manager objects in writing", "they joined after June"],
        qty=[("may carry over {Q} {N} vacation days per year", "How many vacation days per year may {g} carry over?", 2, 15),
             ("may take {Q} {N} paid sick days per year", "How many paid sick days per year may {g} take?", 3, 14),
             ("may work {Q} {N} hours of overtime per week", "How many hours of overtime per week may {g} work?", 2, 12),
             ("may claim {Q} {N} dollars for a home office chair", "How many dollars may {g} claim for a home office chair?", 100, 450)],
        ddl=[("must submit annual leave requests {P} {D}", "By what date must {g} submit annual leave requests?"),
             ("must file expense reports {P} {D}", "By what date must {g} file expense reports?"),
             ("must return benefit enrollment forms {P} {D}", "By what date must {g} return benefit enrollment forms?")],
        filler=["The head office is located on the third floor of the east building.",
                "Coffee and tea are available in the kitchen throughout the day.",
                "The company newsletter is distributed by email every month.",
                "Team meetings usually take place in the large conference room.",
                "The human resources team can be reached through the internal portal.",
                "Several social events are organized for staff during the year.",
                "New hires receive a welcome pack on their first day.",
                "The employee handbook was redesigned with a new layout last spring.",
                "Lockers are provided near the main entrance for personal belongings."]),
    "retail": dict(
        groups=["online customers", "loyalty members", "gift card holders", "wholesale buyers", "first-time shoppers", "store employees"],
        actions=["return opened electronics", "exchange clearance items", "get free shipping", "use discount codes on sale items",
                 "receive a refund in cash", "reserve items for in-store pickup"],
        conds=["the original receipt is missing", "the packaging has been damaged", "the item was bought during a flash sale"],
        qty=[("may return {Q} {N} items per order", "How many items per order may {g} return?", 2, 12),
             ("may receive {Q} {N} percent off accessories", "How many percent off accessories may {g} receive?", 5, 40),
             ("may hold {Q} {N} reserved items at a time", "How many reserved items at a time may {g} hold?", 2, 9),
             ("may redeem {Q} {N} reward points per purchase", "How many reward points per purchase may {g} redeem?", 100, 900)],
        ddl=[("must request returns {P} {D}", "By what date must {g} request returns?"),
             ("must collect reserved orders {P} {D}", "By what date must {g} collect reserved orders?"),
             ("must redeem holiday vouchers {P} {D}", "By what date must {g} redeem holiday vouchers?")],
        filler=["The store opens at nine in the morning on weekdays.",
                "Seasonal decorations are displayed near the front windows.",
                "Customer service staff wear blue uniforms with name badges.",
                "The fitting rooms were renovated with brighter lighting.",
                "Shopping baskets can be found beside the entrance.",
                "Our website features a gallery of new arrivals.",
                "The store layout groups products by category.",
                "Music is played softly throughout the shopping area."]),
    "library": dict(
        groups=["undergraduate students", "graduate students", "visiting scholars", "alumni", "faculty members", "community members"],
        actions=["borrow rare books", "book group study rooms", "renew loans online", "use the printing service",
                 "access the digital archive", "bring food into the reading room"],
        conds=["they have unpaid fines", "their library card has expired", "the item is on hold for another reader"],
        qty=[("may borrow {Q} {N} books at a time", "How many books at a time may {g} borrow?", 3, 30),
             ("may renew a loan {Q} {N} times", "How many times may {g} renew a loan?", 1, 8),
             ("may print {Q} {N} pages per week", "How many pages per week may {g} print?", 20, 300),
             ("may book a study room for {Q} {N} hours per day", "How many hours per day may {g} book a study room for?", 1, 6)],
        ddl=[("must return borrowed laptops {P} {D}", "By what date must {g} return borrowed laptops?"),
             ("must renew their library cards {P} {D}", "By what date must {g} renew their library cards?"),
             ("must submit interlibrary loan requests {P} {D}", "By what date must {g} submit interlibrary loan requests?")],
        filler=["The library building was designed by a well-known architect.",
                "Quiet zones are marked with green signs on each floor.",
                "The main hall contains a collection of historic maps.",
                "Staff at the help desk can explain the catalogue system.",
                "Comfortable armchairs are placed near the large windows.",
                "The library hosts poetry readings on some evenings.",
                "A small cafe operates next to the library entrance.",
                "Wireless internet is available throughout the building."]),
    "airline": dict(
        groups=["economy passengers", "business class passengers", "frequent flyers", "unaccompanied minors", "infants", "crew members"],
        actions=["bring a second carry-on bag", "use the priority boarding lane", "change flights without a fee",
                 "access the airport lounge", "check in a bicycle", "select seats in the exit row"],
        conds=["the flight is fully booked", "they booked through a third-party agent", "the ticket was purchased with miles"],
        qty=[("may check in {Q} {N} bags free of charge", "How many bags free of charge may {g} check in?", 1, 4),
             ("may carry {Q} {N} kilograms of cabin baggage", "How many kilograms of cabin baggage may {g} carry?", 5, 23),
             ("may bring {Q} {N} liquid containers in hand luggage", "How many liquid containers in hand luggage may {g} bring?", 2, 10),
             ("may request {Q} {N} special meals per trip", "How many special meals per trip may {g} request?", 1, 5)],
        ddl=[("must complete online check-in {P} {D}", "By what date must {g} complete online check-in?"),
             ("must request wheelchair assistance {P} {D}", "By what date must {g} request wheelchair assistance?"),
             ("must submit compensation claims {P} {D}", "By what date must {g} submit compensation claims?")],
        filler=["The terminal features a wide selection of restaurants.",
                "Flight attendants will demonstrate the safety procedures before departure.",
                "Window seats offer views of the coastline on this route.",
                "The airline has operated this route for many years.",
                "In-flight magazines are placed in the seat pockets.",
                "The boarding gate is announced on the departure screens.",
                "Blankets are provided on overnight flights.",
                "The aircraft cabin was refurbished with new upholstery."]),
    "university": dict(
        groups=["first-year students", "exchange students", "part-time students", "doctoral candidates", "teaching assistants", "auditing students"],
        actions=["submit assignments late", "take the final exam remotely", "enroll in more than five courses",
                 "drop a course after midterm", "use calculators during exams", "repeat a failed module"],
        conds=["they have missed more than three lectures", "the instructor has not approved it", "the course is already full"],
        qty=[("may enroll in {Q} {N} credits per semester", "How many credits per semester may {g} enroll in?", 12, 24),
             ("may request {Q} {N} extension days per assignment", "How many extension days per assignment may {g} request?", 1, 10),
             ("may miss {Q} {N} lab sessions per term", "How many lab sessions per term may {g} miss?", 1, 6),
             ("may attempt each quiz {Q} {N} times", "How many times may {g} attempt each quiz?", 1, 5)],
        ddl=[("must register for courses {P} {D}", "By what date must {g} register for courses?"),
             ("must pay tuition fees {P} {D}", "By what date must {g} pay tuition fees?"),
             ("must submit thesis proposals {P} {D}", "By what date must {g} submit thesis proposals?")],
        filler=["The campus has a large botanical garden near the science building.",
                "Lecture halls are equipped with modern projectors.",
                "The student union organizes a festival every autumn.",
                "Course materials are posted on the learning platform.",
                "The university was founded more than a century ago.",
                "Bicycle racks are located outside every faculty building.",
                "Office hours are listed on each instructor's web page.",
                "The cafeteria offers vegetarian options every day."]),
    "gym": dict(
        groups=["basic members", "premium members", "student members", "trial users", "personal trainers", "corporate members"],
        actions=["bring guests", "use the sauna", "book personal training sessions", "freeze their membership",
                 "attend group classes", "access the gym after midnight"],
        conds=["their membership fee is overdue", "they have not completed the safety induction", "the class is already full"],
        qty=[("may bring {Q} {N} guests per month", "How many guests per month may {g} bring?", 1, 6),
             ("may book {Q} {N} classes per week", "How many classes per week may {g} book?", 2, 10),
             ("may freeze their membership for {Q} {N} weeks per year", "How many weeks per year may {g} freeze their membership for?", 2, 12),
             ("may use the sauna for {Q} {N} minutes per visit", "How many minutes per visit may {g} use the sauna for?", 10, 45)],
        ddl=[("must renew their membership {P} {D}", "By what date must {g} renew their membership?"),
             ("must cancel class bookings {P} {D}", "By what date must {g} cancel class bookings?"),
             ("must update their payment details {P} {D}", "By what date must {g} update their payment details?")],
        filler=["The gym features a large free-weights area.",
                "Towels can be rented at the front desk.",
                "The changing rooms were recently repainted.",
                "Motivational posters decorate the cardio area.",
                "Water fountains are located on both floors.",
                "The gym playlist is updated regularly.",
                "Mirrors line the walls of the studio.",
                "Members can download the gym app to track workouts."]),
    # ----------------------------------------------------------------- OOD
    "clinic": dict(
        groups=["new patients", "registered patients", "walk-in visitors", "patients under eighteen", "insured patients", "telehealth users"],
        actions=["book same-day appointments", "request prescription refills online", "bring a companion into the exam room",
                 "see a specialist without a referral", "reschedule appointments by text message", "access their lab results online"],
        conds=["they have missed two previous appointments", "their insurance has not been verified", "a doctor has advised against it"],
        qty=[("may request {Q} {N} prescription refills per month", "How many prescription refills per month may {g} request?", 1, 6),
             ("may book {Q} {N} appointments per week", "How many appointments per week may {g} book?", 1, 5),
             ("may receive {Q} {N} free consultations per year", "How many free consultations per year may {g} receive?", 1, 8),
             ("may bring {Q} {N} companions to an appointment", "How many companions may {g} bring to an appointment?", 1, 3)],
        ddl=[("must complete registration forms {P} {D}", "By what date must {g} complete registration forms?"),
             ("must confirm vaccination appointments {P} {D}", "By what date must {g} confirm vaccination appointments?"),
             ("must submit insurance documents {P} {D}", "By what date must {g} submit insurance documents?")],
        filler=["The waiting room has comfortable seating and magazines.",
                "The clinic garden is maintained by local volunteers.",
                "Reception staff greet visitors at the main desk.",
                "Information leaflets are available near the entrance.",
                "The clinic building was extended with a new wing.",
                "Paintings by local artists hang in the corridors.",
                "A pharmacy is located across the street.",
                "Parking spaces are available behind the building."]),
    "it": dict(
        groups=["standard users", "administrators", "external vendors", "guest accounts", "developers", "help desk technicians"],
        actions=["install software on company laptops", "connect personal devices to the network", "share files with external partners",
                 "reset other users' passwords", "access the production database", "use cloud storage for client data"],
        conds=["two-factor authentication is disabled", "the device has not been encrypted", "the security team has not approved it"],
        qty=[("may store {Q} {N} gigabytes in personal cloud folders", "How many gigabytes may {g} store in personal cloud folders?", 5, 200),
             ("may create {Q} {N} virtual machines", "How many virtual machines may {g} create?", 1, 12),
             ("may register {Q} {N} devices", "How many devices may {g} register?", 1, 6),
             ("may attempt {Q} {N} logins before lockout", "How many logins before lockout may {g} attempt?", 3, 10)],
        ddl=[("must rotate their passwords {P} {D}", "By what date must {g} rotate their passwords?"),
             ("must complete security training {P} {D}", "By what date must {g} complete security training?"),
             ("must return decommissioned hardware {P} {D}", "By what date must {g} return decommissioned hardware?")],
        filler=["The server room is cooled by a modern air conditioning system.",
                "The IT department occupies the second floor.",
                "Laptops are delivered with a standard set of applications.",
                "A knowledge base contains answers to common questions.",
                "The network was upgraded to faster switches.",
                "Printers are located in each wing of the office.",
                "The help desk uses a ticketing system to track requests.",
                "Monitors in the meeting rooms support wireless casting."]),
    "housing": dict(
        groups=["tenants", "subtenants", "short-term renters", "property managers", "maintenance contractors", "visiting guests"],
        actions=["keep pets in the apartment", "paint the walls", "use the rooftop terrace", "install a satellite dish",
                 "park in the visitor spaces", "host gatherings in the courtyard"],
        conds=["the landlord has not given written consent", "rent is more than one week overdue", "neighbours have filed a complaint"],
        qty=[("may keep {Q} {N} pets per unit", "How many pets per unit may {g} keep?", 1, 4),
             ("may invite {Q} {N} guests to the rooftop", "How many guests may {g} invite to the rooftop?", 2, 15),
             ("may use {Q} {N} storage lockers", "How many storage lockers may {g} use?", 1, 4),
             ("may park {Q} {N} vehicles on site", "How many vehicles may {g} park on site?", 1, 3)],
        ddl=[("must pay monthly rent {P} {D}", "By what date must {g} pay monthly rent?"),
             ("must give notice of moving out {P} {D}", "By what date must {g} give notice of moving out?"),
             ("must remove items from the hallway {P} {D}", "By what date must {g} remove items from the hallway?")],
        filler=["The building has a bright lobby with large plants.",
                "Mail is delivered to the boxes near the entrance.",
                "The elevator was modernized a few years ago.",
                "A laundry room is located in the basement.",
                "The courtyard features a small fountain.",
                "Recycling bins are collected from the back alley.",
                "The building facade was cleaned last summer.",
                "Bicycle storage is available near the garage."]),
    "bank": dict(
        groups=["savings account holders", "business clients", "joint account holders", "student account holders", "premium clients", "new customers"],
        actions=["withdraw cash abroad without fees", "open a second account online", "request a higher credit limit",
                 "transfer money internationally", "order a replacement card for free", "use the mobile check deposit"],
        conds=["the account is less than three months old", "identity verification is incomplete", "the account is overdrawn"],
        qty=[("may make {Q} {N} free transfers per month", "How many free transfers per month may {g} make?", 2, 20),
             ("may withdraw {Q} {N} dollars per day", "How many dollars per day may {g} withdraw?", 200, 2000),
             ("may hold {Q} {N} debit cards", "How many debit cards may {g} hold?", 1, 4),
             ("may order {Q} {N} checkbooks per year", "How many checkbooks per year may {g} order?", 1, 6)],
        ddl=[("must update their tax information {P} {D}", "By what date must {g} update their tax information?"),
             ("must activate new cards {P} {D}", "By what date must {g} activate new cards?"),
             ("must dispute card transactions {P} {D}", "By what date must {g} dispute card transactions?")],
        filler=["The bank branch has a modern open-plan design.",
                "Advisors are available to discuss financial planning.",
                "The lobby displays historic photographs of the city.",
                "Customers can collect brochures at the information stand.",
                "The branch was relocated to a larger building.",
                "Self-service machines are located in the foyer.",
                "The bank sponsors a local youth football team.",
                "Free water is offered to customers in the waiting area."]),
}
ID_DOMAINS = ["hr", "retail", "library", "airline", "university", "gym"]
OOD_DOMAINS = ["clinic", "it", "housing", "bank"]

# Templates. {G}/{g} group, {a} action, {c} condition. Disjoint between ID and OOD.
TPL = {
    "ID": dict(
        pos=["{G} may {a}.", "{G} are allowed to {a}.", "{G} are permitted to {a}."],
        neg=["{G} may not {a}.", "{G} are not allowed to {a}.", "{G} cannot {a}."],
        exc=["Everyone may {a}, except {g}.", "All members may {a} except {g}.", "Everyone may {a} unless they are {g}."],
        unless=["{G} may {a} unless {c}."],
        qtyq=["at most", "up to", "no more than"],
        preps=["by", "no later than"],
        prefix=["As stated in the official handbook,", "According to the current guidelines,", "Please note that",
                "In line with standard practice,", "As a general matter,", "For the avoidance of doubt,"],
        suffix=[", as agreed by the committee", ", in accordance with the regulations", ", which has been the case for many years"],
    ),
    "OOD": dict(
        pos=["{G} are entitled to {a}.", "It is acceptable for {g} to {a}.", "{G} are free to {a}."],
        neg=["{G} are never allowed to {a}.", "Under no circumstances may {g} {a}.", "It is not acceptable for {g} to {a}."],
        exc=["With the exception of {g}, everyone may {a}.", "Everyone other than {g} may {a}.", "Everyone may {a}, excluding {g}."],
        unless=["Unless {c}, {g} may {a}.", "{G} are entitled to {a}, except when {c}."],
        qtyq=["a maximum of", "not more than"],
        preps=["before", "on or before"],
        prefix=["Following a recent review by the board,", "It should be emphasized that", "As has been communicated previously,",
                "Under the revised terms,"],
        suffix=[", as confirmed in the latest update", ", following consultation with stakeholders"],
    ),
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def _cap(s):
    return s[0].upper() + s[1:]


def _sentence(core, tpl, rng, fluff_p=0.6):
    """Wrap a core rule (string, no final period) with optional droppable fluff."""
    core = core.rstrip(".")
    pre = rng.choice(tpl["prefix"]) if rng.random() < fluff_p else None
    suf = rng.choice(tpl["suffix"]) if rng.random() < fluff_p * 0.6 else None
    words, labels = [], []
    if pre:
        pw = pre.split()
        words += pw
        labels += [0] * len(pw)
        core = core[0].lower() + core[1:]
    else:
        core = _cap(core)
    cw = core.split()
    if suf:
        cw[-1] = cw[-1] + ","
        sw = suf.lstrip(", ").split()
        sw[-1] += "."
        words += cw
        labels += [1] * len(cw)
        words += sw
        labels += [0] * len(sw)
    else:
        cw[-1] += "."
        words += cw
        labels += [1] * len(cw)
    return words, labels


def _fmt(t, g=None, a=None, c=None):
    out = t
    if g is not None:
        out = out.replace("{G}", _cap(g)).replace("{g}", g)
    if a is not None:
        out = out.replace("{a}", a)
    if c is not None:
        out = out.replace("{c}", c)
    return out


def _rand_date(rng):
    return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}"


def _rule(kind, d, tpl, rng, g, a=None, c=None, facet=None, val=None, polarity=True):
    """Return core rule text."""
    if kind == "neg":
        return _fmt(rng.choice(tpl["pos"] if polarity else tpl["neg"]), g=g, a=a)
    if kind == "exc":
        return _fmt(rng.choice(tpl["exc"]), g=g, a=a)
    if kind == "unless":
        return _fmt(rng.choice(tpl["unless"]), g=g, a=a, c=c)
    if kind == "qty":
        vp = facet[0].replace("{Q}", rng.choice(tpl["qtyq"])).replace("{N}", str(val))
        return f"{_cap(g)} {vp}"
    if kind == "time":
        vp = facet[0].replace("{P}", rng.choice(tpl["preps"])).replace("{D}", val)
        return f"{_cap(g)} {vp}"
    raise ValueError(kind)


def make_example(rng, domain, split_tpl, kind, twin=False):
    """`twin=True` builds the minimal-pair partner: the same random draws, with only the target
    constraint (or the group/condition asked about) changed so that the gold answer differs."""
    d = DOMAINS[domain]
    tpl = TPL[split_tpl]
    groups = d["groups"][:]
    rng.shuffle(groups)
    g, g2 = groups[0], groups[1]
    actions = d["actions"][:]
    rng.shuffle(actions)
    a = actions[0]
    used_actions = {a}
    rules = []  # list of (core_text, is_target)

    if kind == "neg":
        pol = (rng.random() < 0.5) != twin
        rules.append((_rule("neg", d, tpl, rng, g, a=a, polarity=pol), True))
        rules.append((_rule("neg", d, tpl, rng, g2, a=a, polarity=not pol), False))
        question, answer, atype = f"Can {g} {a}?", ("yes" if pol else "no"), "yesno"
    elif kind == "exc":
        rules.append((_rule("exc", d, tpl, rng, g, a=a), True))
        if (rng.random() < 0.5) != twin:
            question, answer = f"Can {g} {a}?", "no"
        else:
            question, answer = f"Can {g2} {a}?", "yes"
        atype = "yesno"
    elif kind == "unless":
        c, c_other = rng.sample(d["conds"], 2)
        rules.append((_rule("unless", d, tpl, rng, g, a=a, c=c), True))
        rules.append((_rule("neg", d, tpl, rng, g2, a=a, polarity=True), False))
        # balanced: asking about the excepted condition -> no; about any other condition -> yes
        if (rng.random() < 0.5) != twin:
            question, answer = f"Can {g} {a} if {c}?", "no"
        else:
            question, answer = f"Can {g} {a} if {c_other}?", "yes"
        atype = "yesno"
    elif kind == "qty":
        f = rng.choice(d["qty"])
        v1, v2 = rng.sample(range(f[2], f[3] + 1), 2)
        if twin:
            v1, v2 = v2, v1
        rules.append((_rule("qty", d, tpl, rng, g, facet=f, val=v1), True))
        rules.append((_rule("qty", d, tpl, rng, g2, facet=f, val=v2), False))
        question, answer, atype = f[1].replace("{g}", g), str(v1), "number"
    elif kind == "time":
        f = rng.choice(d["ddl"])
        d1, d2 = _rand_date(rng), _rand_date(rng)
        while d2 == d1:
            d2 = _rand_date(rng)
        if twin:
            d1, d2 = d2, d1
        rules.append((_rule("time", d, tpl, rng, g, facet=f, val=d1), True))
        rules.append((_rule("time", d, tpl, rng, g2, facet=f, val=d2), False))
        question, answer, atype = f[1].replace("{g}", g), d1, "date"
    else:
        raise ValueError(kind)

    # distractor rules on *other* actions / facets (never conflict with the target)
    other_actions = [x for x in actions if x not in used_actions]
    other_qty = [f for f in d["qty"] if f[1] not in question]
    other_ddl = [f for f in d["ddl"] if f[1].replace("{g}", g) != question]
    for _ in range(rng.randint(3, 5)):
        k = rng.choice(["neg", "exc", "qty", "time", "unless"])
        gg = rng.choice(d["groups"])
        if k in ("neg", "exc", "unless") and other_actions:
            aa = other_actions.pop()
            rules.append((_rule(k, d, tpl, rng, gg, a=aa, c=rng.choice(d["conds"]), polarity=rng.random() < 0.5), False))
        elif k == "qty" and other_qty:
            f = rng.choice(other_qty)
            rules.append((_rule("qty", d, tpl, rng, gg, facet=f, val=rng.randint(f[2], f[3])), False))
        elif other_ddl:
            f = rng.choice(other_ddl)
            rules.append((_rule("time", d, tpl, rng, gg, facet=f, val=_rand_date(rng)), False))

    sents = []
    for core, is_t in rules:
        w, lab = _sentence(core, tpl, rng)
        if not is_t:
            lab = [0] * len(lab)
        sents.append((w, lab))
    for fs in rng.sample(d["filler"], rng.randint(4, 7)):
        sents.append((fs.split(), [0] * len(fs.split())))
    rng.shuffle(sents)
    words, labels = [], []
    for w, lab in sents:
        words += w
        labels += lab
    return dict(domain=domain, kind=kind, question=question, answer=answer, answer_type=atype,
                words=words, labels=labels)


KINDS = ["neg", "exc", "unless", "qty", "time"]


def generate(n, domains, split_tpl, seed, twins=False):
    """n examples; with `twins`, n // 2 minimal pairs (ids `<id>` and `<id>-t`)."""
    rng = random.Random(seed)
    out = []
    for i in range(n // 2 if twins else n):
        kind, dom = KINDS[i % len(KINDS)], rng.choice(domains)
        state = rng.getstate()
        ex = make_example(rng, dom, split_tpl, kind)
        ex["id"] = f"syn-{split_tpl}-{seed}-{i}"
        out.append(ex)
        if twins:
            end = rng.getstate()
            rng.setstate(state)
            tw = make_example(rng, dom, split_tpl, kind, twin=True)
            assert rng.getstate() == end and tw["answer"] != ex["answer"]
            tw["id"] = ex["id"] + "-t"
            out.append(tw)
    return out


def build_all(out_dir, n_train=6000, n_dev=500, n_test=600, seed=13):
    splits = {
        "syn_train": generate(n_train, ID_DOMAINS, "ID", seed),
        "syn_dev": generate(n_dev, ID_DOMAINS, "ID", seed + 1),
        "syn_test_id": generate(n_test, ID_DOMAINS, "ID", seed + 2, twins=True),
        "syn_test_ood": generate(n_test, OOD_DOMAINS, "OOD", seed + 3, twins=True),
    }
    for name, rows in splits.items():
        with open(f"{out_dir}/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return {k: len(v) for k, v in splits.items()}


if __name__ == "__main__":
    import sys
    rng = random.Random(0)
    for k in KINDS:
        ex = make_example(rng, "hr", "ID", k)
        print(k, "|", ex["question"], "->", ex["answer"])
        print("   KEEP:", " ".join(w for w, l in zip(ex["words"], ex["labels"]) if l))
        print("   len:", len(ex["words"]))
    ex = make_example(rng, "bank", "OOD", "unless")
    print(" ".join(ex["words"]))
    if len(sys.argv) > 1:
        print(build_all(sys.argv[1]))
