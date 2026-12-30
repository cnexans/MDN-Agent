"""Tarifas de los modelos, para estimar el costo de cada pedido con los tokens que informa la API.

Son las tarifas por 1M de tokens del informe (README, sección Costos), que salen de guías de precios de terceros
(diciembre de 2026), no de la página oficial de OpenAI. Los tokens de razonamiento ya vienen dentro de los de
salida. La entrada leída de caché se cobra a la tarifa completa de entrada (el informe no tiene la tarifa de
caché), así que el costo es una cota superior. Un modelo sin tarifa no tiene costo (None): no se inventa.
"""
import re

# modelo -> (dólares por 1M de tokens de entrada, de salida)
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    'gpt-6-luna': (0.10, 0.50),
    'gpt-6.1-terra': (1.00, 5.00),
    'gpt-6.1-sol': (2.00, 10.00),
    'gpt-4.1-mini': (0.40, 1.60),
    'text-embedding-3-small': (0.02, 0.0),
}

SNAPSHOT = re.compile(r'-\d{4}-\d{2}-\d{2}$')    # 'gpt-4.1-mini-2025-04-14' -> 'gpt-4.1-mini'


def price(model: str | None) -> tuple[float, float] | None:
    """La tarifa de un modelo, o None si no tiene.

    Args:
        model: nombre del modelo, con o sin proveedor ('openai:gpt-6-luna') y con o sin fecha de snapshot.

    Returns:
        (dólares por 1M de tokens de entrada, de salida), o None.
    """
    if not model:
        return None
    name = model.partition(':')[2] or model
    return PRICES_PER_MILLION.get(name) or PRICES_PER_MILLION.get(SNAPSHOT.sub('', name))


def cost_usd(model: str | None, input_tokens: int, output_tokens: int = 0) -> float | None:
    """Costo estimado de una llamada.

    Args:
        model: nombre del modelo (ver price).
        input_tokens: tokens de entrada según la API (incluye los de caché).
        output_tokens: tokens de salida según la API (incluye los de razonamiento).

    Returns:
        El costo en dólares, o None si el modelo no tiene tarifa.
    """
    tariff = price(model)
    if tariff is None:
        return None
    return (input_tokens * tariff[0] + output_tokens * tariff[1]) / 1_000_000
