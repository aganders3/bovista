"""What this adds to the View menu of napari's window."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app_model.types import Action, SubmenuItem, ToggleRule
from bovista import Transparency
from napari._app_model import get_app_model
from napari._app_model.constants import MenuGroup, MenuId
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication, QInputDialog

from napari_bovista.transparency import PEELED_LAYERS, choices, set_transparency, transparency_of

TRANSPARENCY_MENU = 'napari/view/bovista_transparency'
# Says whose it is, as nothing else in napari's own menus does.
TITLE = 'Blend Translucent Layers (Bovista)'


def add_menu() -> Callable[[], None] | None:
    """Returns what removes it, or None if napari has it already."""
    app = get_app_model()
    if any(action.id in app.commands for action in ACTIONS):
        return None
    submenu = SubmenuItem(submenu=TRANSPARENCY_MENU, title=TITLE, group=MenuGroup.RENDER)
    remove_actions = app.register_actions(ACTIONS)
    remove_submenu = app.menus.append_menu_items([(MenuId.MENUBAR_VIEW, submenu)])

    def remove() -> None:
        remove_submenu()
        remove_actions()

    return remove


# napari finds what to call these functions with by the types of their arguments.
def _choice(order: int, label: str) -> Action:
    def now(viewer: ViewerModel) -> tuple[dict[str, Any], bool]:
        return next(choice for name, *choice in choices(viewer) if name == label)

    def choose(viewer: ViewerModel) -> None:
        set_transparency(viewer, **now(viewer)[0])

    def is_chosen(viewer: ViewerModel) -> bool:
        return now(viewer)[1]

    return _action(str(order), label, order, choose, is_chosen)


def _action(name: str, label: str, order: int, callback: Callable, is_chosen: Callable) -> Action:
    return Action(
        id=f'napari-bovista.transparency.{name}',
        title=label.title(),  # as in the rest of napari's menus
        callback=callback,
        toggled=ToggleRule(get_current=is_chosen),
        menus=[{'id': TRANSPARENCY_MENU, 'order': order}],
        palette=False,  # the titles only make sense in the submenu
    )


def _ask_layers(viewer: ViewerModel) -> None:
    current = transparency_of(viewer).describe()
    layers, accepted = QInputDialog.getInt(
        QApplication.activeWindow(), TITLE, 'Surfaces to sort at each pixel, from the nearest:',
        current.get('layers', Transparency.Peeled().layers), 1, Transparency.MAX_LAYERS,
    )
    if accepted:
        set_transparency(viewer, 'peeled', layers, current.get('inner_surfaces', False))


def _is_other_number(viewer: ViewerModel) -> bool:
    return transparency_of(viewer).describe().get('layers', PEELED_LAYERS[0]) not in PEELED_LAYERS


*_labels, _inner_label = [label for label, *_ in choices(ViewerModel())]
ACTIONS = [_choice(order, label) for order, label in enumerate(_labels)]
ACTIONS.append(_action('other', 'Sorted, other number…', len(ACTIONS), _ask_layers, _is_other_number))
ACTIONS.append(_choice(len(ACTIONS), _inner_label))
