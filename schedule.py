"""Which clients take part in each round, and when the attacker acts."""

import random


def choose_malicious_clients(num_clients, num_malicious, clients_per_round, seed):
    """Draw the malicious client ids at random (seeded)."""
    if not 0 <= num_malicious <= num_clients:
        raise ValueError(f"num_malicious_clients={num_malicious} must be in [0, {num_clients}].")
    num_benign = num_clients - num_malicious
    if num_benign < clients_per_round:
        raise ValueError(
            f"Not enough benign clients ({num_benign}) to fill {clients_per_round} slots per "
            f"round; reduce num_malicious_clients.")
    return sorted(random.Random(seed + 999).sample(range(num_clients), num_malicious))


def build_participation_schedule(attacker_cfg, malicious_ids, num_rounds, seed):
    """For every round, return which malicious client attacks that round (or None).

    An attack happens only inside [start_round, end_round], with probability
    ``participation_probability``. At most one malicious client acts per round;
    several malicious clients take turns (round-robin). One draw is made every
    round, so the draws do not depend on the attack window.
    """
    rng = random.Random(seed + 12345)
    enabled = bool(attacker_cfg.get("enabled", True)) and bool(malicious_ids)
    prob = float(attacker_cfg.get("participation_probability", 0.20))
    start = int(attacker_cfg.get("start_round", 0))
    end = int(attacker_cfg.get("end_round", 500))

    schedule = []
    attack_count = 0
    for round_index in range(num_rounds):
        draw = rng.random()
        if enabled and start <= round_index <= end and draw < prob:
            schedule.append(malicious_ids[attack_count % len(malicious_ids)])
            attack_count += 1
        else:
            schedule.append(None)
    return schedule


def attack_window(schedule):
    """(first, last) round in which the attacker participates, or None if it never does.

    The trigger does not exist before ``first`` and no longer changes after
    ``last``, so this is the range over which PSNR is tracked.
    """
    rounds = [r for r, client in enumerate(schedule) if client is not None]
    return (rounds[0], rounds[-1]) if rounds else None
