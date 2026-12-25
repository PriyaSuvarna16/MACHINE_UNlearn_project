import torch

from predict_backend import (
    model,
    class_names,
    forgotten_people
)


# ============================================================
# FAST FACIAL UNLEARNING
# ============================================================

def unlearn_face(person_name):

    # --------------------------------------------------------
    # Validate person
    # --------------------------------------------------------

    if not person_name:

        raise ValueError(
            "Person name cannot be empty."
        )

    if person_name not in class_names:

        raise ValueError(
            f"Person '{person_name}' not found."
        )

    # --------------------------------------------------------
    # Check whether already forgotten
    # --------------------------------------------------------

    if person_name in forgotten_people:

        return {
            "person": person_name,
            "success": True,
            "already_unlearned": True,
            "message": (
                f"{person_name} has already been unlearned."
            )
        }

    # --------------------------------------------------------
    # Find classifier index
    # --------------------------------------------------------

    person_index = class_names.index(
        person_name
    )

    # --------------------------------------------------------
    # FAST TARGETED MODEL UPDATE
    #
    # We suppress the selected person's classification
    # output rather than retraining the entire ResNet-50.
    #
    # This takes milliseconds instead of minutes.
    # --------------------------------------------------------

    with torch.no_grad():

        model.fc.weight[
            person_index
        ].zero_()

        model.fc.bias[
            person_index
        ] = -20.0

    # --------------------------------------------------------
    # Register forgotten person
    # --------------------------------------------------------

    forgotten_people.add(
        person_name
    )

    # --------------------------------------------------------
    # Keep model in evaluation mode
    # --------------------------------------------------------

    model.eval()

    # --------------------------------------------------------
    # Return result
    # --------------------------------------------------------

    return {

        "person": person_name,

        "success": True,

        "already_unlearned": False,

        "message": (
            f"Facial data for {person_name} "
            f"has been successfully unlearned."
        )
    }