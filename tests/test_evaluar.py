"""Pruebas de evaluar.py con datos ficticios; no se conectan a OpenRouter."""

import json
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluar import (  # noqa: E402
    CasosCsv,
    ClienteOpenRouter,
    ErrorConsulta,
    ErrorCuenta,
    ErrorEvaluacion,
    JuezModelo,
    Peticion,
    ResultadosCsv,
    ServicioConsulta,
    ServicioJuicio,
)

CABECERA = "id,entrada,respuesta_esperada,criterio,fenomeno\n"
CASOS_FICTICIOS = CABECERA + (
    '1,"FICTICIO: suma 2, y 2",4,Dice 4,prueba\n2,FICTICIO: di hola,hola,Saluda,prueba\n'
)


class ClienteFalso:
    def __init__(self, responder):
        self._responder = responder
        self.peticiones = []

    def completar(self, peticion):
        self.peticiones.append(peticion)
        return self._responder(peticion)


@pytest.fixture
def casos(tmp_path):
    ruta = tmp_path / "casos.csv"
    ruta.write_text(CASOS_FICTICIOS, encoding="utf-8")
    return CasosCsv(ruta)


@pytest.fixture
def resultados(tmp_path):
    return ResultadosCsv(tmp_path / "resultados.csv")


def consultar(cliente, casos, resultados, modelos=("m/a", "m/b")):
    return ServicioConsulta(cliente, casos, resultados, modelos, lambda _: None).ejecutar()


def juzgar(cliente, casos, resultados):
    juez = JuezModelo(cliente, "m/juez")
    return ServicioJuicio(juez, casos, resultados, lambda _: None).ejecutar()


def corregir_todo(resultados):
    filas = resultados.leer()
    for fila in filas:
        fila.correccion_humana = "Correcta"
        fila.justificacion_humana = "mía; con ñ, comas\ny saltos"
    resultados.guardar(filas)


def test_todos_los_modelos_reciben_los_mismos_parametros(casos, resultados):
    cliente = ClienteFalso(lambda _: "respuesta")
    assert consultar(cliente, casos, resultados) == 0
    assert [(f.id, f.modelo) for f in resultados.leer()] == [
        ("1", "m/a"), ("1", "m/b"), ("2", "m/a"), ("2", "m/b"),
    ]
    assert len({(p.instruccion_sistema, p.temperatura) for p in cliente.peticiones}) == 1


def test_repetir_solo_consulta_lo_que_falta_y_conserva_correcciones(casos, resultados):
    def falla_b(peticion):
        if peticion.modelo == "m/b":
            raise ErrorConsulta("caído")
        return "respuesta"

    assert consultar(ClienteFalso(falla_b), casos, resultados) == 2
    corregir_todo(resultados)
    cliente = ClienteFalso(lambda _: "respuesta")
    assert consultar(cliente, casos, resultados) == 0
    assert [p.modelo for p in cliente.peticiones] == ["m/b", "m/b"]
    assert [f.justificacion_humana for f in resultados.leer() if f.modelo == "m/a"] == [
        "mía; con ñ, comas\ny saltos"
    ] * 2


def test_avisa_si_cambia_la_entrada_de_un_caso_ya_consultado(casos, resultados, tmp_path):
    consultar(ClienteFalso(lambda _: "respuesta"), casos, resultados)
    ruta = tmp_path / "casos.csv"
    ruta.write_text(CASOS_FICTICIOS.replace("di hola", "di adiós"), encoding="utf-8")
    with pytest.raises(ErrorEvaluacion, match="ha cambiado"):
        consultar(ClienteFalso(lambda _: "x"), casos, resultados)


def test_el_juez_espera_a_la_correccion_humana(casos, resultados):
    consultar(ClienteFalso(lambda _: "respuesta"), casos, resultados)
    cliente = ClienteFalso(lambda _: "")
    with pytest.raises(ErrorEvaluacion, match="Faltan 4"):
        juzgar(cliente, casos, resultados)
    assert cliente.peticiones == []


def test_el_juez_no_ve_modelo_ni_correccion_y_conserva_lo_escrito(casos, resultados):
    consultar(ClienteFalso(lambda _: "respuesta"), casos, resultados)
    corregir_todo(resultados)
    veredicto = json.dumps({"valoracion": "incorrecta", "justificacion": "no"})
    cliente = ClienteFalso(lambda _: veredicto)
    assert juzgar(cliente, casos, resultados) == 0
    assert all("m/a" not in p.mensaje and "mía" not in p.mensaje for p in cliente.peticiones)
    for fila in resultados.leer():
        assert (fila.correccion_humana, fila.valoracion_juez) == ("Correcta", "incorrecta")
    juzgar(cliente, casos, resultados)
    assert len(cliente.peticiones) == 4


@pytest.mark.parametrize("contenido", ["no es json", "[]", '{"valoracion": "regular", "justificacion": ""}'])
def test_un_veredicto_invalido_no_se_guarda(casos, resultados, contenido):
    consultar(ClienteFalso(lambda _: "respuesta"), casos, resultados)
    corregir_todo(resultados)
    assert juzgar(ClienteFalso(lambda _: contenido), casos, resultados) == 4
    assert not any(fila.valoracion_juez for fila in resultados.leer())


def test_lee_el_csv_de_excel_en_espanol(tmp_path):
    ruta = tmp_path / "casos.csv"
    texto = CABECERA.replace(",", ";") + '1;"FICTICIO: a; b, c";x;y;ironía\r\n;;;;\r\n'
    ruta.write_bytes(texto.encode("utf-8-sig"))
    assert [caso.entrada for caso in CasosCsv(ruta).leer()] == ["FICTICIO: a; b, c"]


@pytest.mark.parametrize(
    ("contenido", "mensaje"),
    [
        (b"id,entrada\n1,a\n", "faltan columnas"),
        (CABECERA.encode() + b"1,a, b,c,d,e\n", "no cuadra"),
        (CABECERA.encode() + b"1,a,,c,d\n", "falta respuesta_esperada"),
        (CABECERA.encode() + b"1,a,b,c,d\n1,a,b,c,d\n", "repetidos"),
        (CABECERA.encode() + "1,ñ,b,c,d\n".encode("cp1252"), "UTF-8"),
    ],
)
def test_rechaza_casos_mal_formados(tmp_path, contenido, mensaje):
    ruta = tmp_path / "casos.csv"
    ruta.write_bytes(contenido)
    with pytest.raises(ErrorEvaluacion, match=mensaje):
        CasosCsv(ruta).leer()


class SesionFalsa:
    def __init__(self, *respuestas):
        self._respuestas = list(respuestas)
        self.cuerpos = []

    def post(self, url, headers, json, timeout):
        self.cuerpos.append(json)
        codigo, datos, cabeceras = self._respuestas.pop(0)
        respuesta = requests.Response()
        respuesta.status_code = codigo
        respuesta.headers.update(cabeceras)
        respuesta._content = globals()["json"].dumps(datos).encode()
        return respuesta


def exito(texto="hola", fin="stop"):
    return 200, {"choices": [{"finish_reason": fin, "message": {"content": texto}}]}, {}


PETICION = Peticion("m/a", "sistema", "mensaje", temperatura=0.0)


def test_reintenta_los_errores_temporales():
    esperas = []
    sesion = SesionFalsa((429, {"error": {}}, {"Retry-After": "7"}), (503, {}, {}), exito())
    assert ClienteOpenRouter("clave", sesion, esperas.append).completar(PETICION) == "hola"
    assert esperas == [7, 4]
    assert sesion.cuerpos[0]["temperature"] == 0.0
    assert sesion.cuerpos[0]["provider"] == {"require_parameters": True}


def test_no_espera_horas_si_se_agota_el_cupo_diario():
    esperas = []
    agotado = (429, {"error": {"code": 429, "message": "cupo diario"}}, {"Retry-After": "36000"})
    with pytest.raises(ErrorConsulta, match="cupo diario"):
        ClienteOpenRouter("clave", SesionFalsa(agotado), esperas.append).completar(PETICION)
    assert esperas == []


def test_el_esfuerzo_de_razonamiento_solo_se_envia_si_se_indica():
    sesion = SesionFalsa(exito(), exito())
    cliente = ClienteOpenRouter("clave", sesion)
    cliente.completar(PETICION)
    cliente.completar(Peticion("m/juez", "s", "m", esfuerzo_razonamiento="low"))
    assert "reasoning" not in sesion.cuerpos[0]
    assert sesion.cuerpos[1]["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize(
    ("respuesta", "tipo"),
    [
        ((401, {"error": {"code": 401, "message": "clave"}}, {}), ErrorCuenta),
        ((404, {"error": {"code": 404, "message": "modelo"}}, {}), ErrorConsulta),
        ((200, {"error": {"code": 502, "message": "caído"}}, {}), ErrorConsulta),
        (exito("a medias", "length"), ErrorConsulta),
        (exito(""), ErrorConsulta),
    ],
)
def test_los_fallos_no_se_guardan_como_respuestas(respuesta, tipo):
    with pytest.raises(tipo):
        ClienteOpenRouter("clave", SesionFalsa(respuesta), lambda _: None).completar(PETICION)
