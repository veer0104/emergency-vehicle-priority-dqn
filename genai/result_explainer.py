import json

from genai.llm_client import generate_text


SYSTEM_PROMPT = """
Write a short report about a SUMO emergency-vehicle simulation.

Use only the supplied scenario, metrics, and measurement notes.

Requirements:
- Do not invent baseline results or improvement percentages.
- Do not claim access to the neural network's internal reasoning.
- Do not claim that one run proves generalization or real-world safety.
- Distinguish completed vehicle counts from vehicles-per-second throughput.
- Describe the setting as one intersection and one ambulance.
- Explain that negative reward can result from accumulated penalties.
- Mention the measurement limitations briefly.
- If travel time is missing or nonpositive, flag invalid results.
- Keep the report under 220 words.

Use these headings:
Observed results
Interpretation
Limitations
"""


def explain_results(scenario, metrics):
    evidence = {
        "scenario": scenario,
        "metrics": metrics,
        "measurement_notes": [
            "Waiting is the latest cached accumulated waiting value "
            "before vehicle arrival, not independently verified trip-wide "
            "waiting.",
            "Stops use a speed threshold below 0.1 m/s and may include "
            "initial stationary insertion.",
            "The model was trained with departures sampled from "
            "30, 90, 150, 210, 270, and 330 seconds.",
        ],
    }

    return generate_text(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=json.dumps(evidence, indent=2),
    )
