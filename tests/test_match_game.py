"""Phase 2.2 acceptance tests: players, random openings and a single game."""

from __future__ import annotations

import io
import random

import chess
import chess.pgn
import chess.variant
import pytest

from dhchess.board import KING_BLAST, capture_blast, new_board
from dhchess.engine import Engine, SearchLimits
from dhchess.eval.material import MaterialEvaluator
from dhchess.match import (
    DEFAULT_MAX_PLIES,
    EnginePlayer,
    GameRecord,
    IllegalMoveError,
    Player,
    RandomPlayer,
    opening_is_playable,
    play_game,
    random_opening,
)


class ScriptedPlayer:
    """Plays a fixed list of UCI moves; used to force known games."""

    def __init__(self, name: str, moves: list[str]) -> None:
        self.name = name
        self._script = moves
        self._next = 0
        self.new_game_calls = 0

    def new_game(self) -> None:
        self.new_game_calls += 1
        self._next = 0

    def choose_move(self, board: chess.variant.AtomicBoard) -> chess.Move:
        move = chess.Move.from_uci(self._script[self._next])
        self._next += 1
        return move


class BoardSpy:
    """Records what it was shown, then plays the first legal move in UCI order."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.seen_types: set[type] = set()
        self.seen_fens: list[str] = []

    def new_game(self) -> None:
        pass

    def choose_move(self, board: chess.variant.AtomicBoard) -> chess.Move:
        self.seen_types.add(type(board))
        self.seen_fens.append(board.fen())
        move = min(board.legal_moves, key=lambda m: m.uci())
        board.push(chess.Move.null())  # a careless player messes with the board ...
        board.pop()  # ... and restores it; play_game must still work
        return move


def uci(moves: list[chess.Move]) -> list[str]:
    return [m.uci() for m in moves]


# ---------------------------------------------------------------- players


def test_players_satisfy_protocol() -> None:
    engine_player = EnginePlayer(Engine(MaterialEvaluator()), SearchLimits(depth=1))
    assert isinstance(RandomPlayer(seed=1), Player)
    assert isinstance(engine_player, Player)
    assert engine_player.name == "material"  # defaults to the evaluator's name
    assert EnginePlayer(Engine(), SearchLimits(depth=1), name="x").name == "x"
    assert RandomPlayer(seed=1).name == "random"


def test_random_player_plays_legal_moves_and_is_seeded() -> None:
    def sequence(seed: int) -> list[str]:
        board, player, out = new_board(), RandomPlayer(seed=seed), []
        for _ in range(30):
            if board.is_game_over():
                break
            move = player.choose_move(board)
            assert move in board.legal_moves
            out.append(move.uci())
            board.push(move)
        return out

    assert sequence(3) == sequence(3)
    assert sequence(3) != sequence(4)


def test_random_player_does_not_modify_board() -> None:
    board = new_board()
    before = board.fen()
    RandomPlayer(seed=0).choose_move(board)
    assert board.fen() == before


def test_engine_player_finds_king_explosion() -> None:
    # After 1.Nf3 e6 2.Ne5 a6, Nxf7 or Nxd7 explodes the king on e8.
    board = new_board("rnbqkbnr/1ppp1ppp/p3p3/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 3")
    move = EnginePlayer(Engine(MaterialEvaluator()), SearchLimits(depth=2)).choose_move(board)
    assert move.uci() in {"e5f7", "e5d7"}
    assert board.fen() == "rnbqkbnr/1ppp1ppp/p3p3/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 3"


# ---------------------------------------------------------------- openings


def test_random_opening_is_deterministic_per_rng_seed() -> None:
    a = random_opening(random.Random(42), plies=4)
    b = random_opening(random.Random(42), plies=4)
    c = random_opening(random.Random(43), plies=4)
    assert uci(a) == uci(b)
    assert uci(a) != uci(c)


@pytest.mark.parametrize("plies", [0, 1, 4, 6])
def test_random_opening_length_and_legality(plies: int) -> None:
    rng = random.Random(plies)
    for _ in range(25):
        moves = random_opening(rng, plies=plies)
        assert len(moves) == plies
        board = new_board()
        for move in moves:
            assert move in board.legal_moves
            board.push(move)


def test_random_openings_are_playable() -> None:
    """No opening may end the game or hand the side to move a king explosion."""
    rng = random.Random(0)
    for _ in range(300):
        board = new_board()
        for move in random_opening(rng, plies=4):
            board.push(move)
        assert not board.is_game_over(claim_draw=True)
        assert not any(
            capture_blast(board, m) >= KING_BLAST for m in board.generate_legal_captures()
        ), board.fen()


def test_opening_is_playable() -> None:
    assert opening_is_playable(new_board())
    # Side to move (White) can explode the black king: not a fair opening.
    assert not opening_is_playable(
        new_board("rnbqkbnr/1ppp1ppp/p3p3/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 3")
    )
    # Game already over (White's king exploded).
    assert not opening_is_playable(
        new_board("rnb1kbnr/pppp1ppp/8/4p3/8/8/PPPP1PPP/RNB2BNR w kq - 0 3")
    )


def test_random_opening_does_not_retry_forever_on_fixed_rng() -> None:
    # A fresh Random per call must still produce openings quickly (it retries internally).
    for seed in range(50):
        assert len(random_opening(random.Random(seed), plies=4)) == 4


# ---------------------------------------------------------------- play_game


def test_play_game_king_explosion_win() -> None:
    white = ScriptedPlayer("w", ["g1f3", "f3e5", "e5f7"])
    black = ScriptedPlayer("b", ["e7e6", "a7a6"])
    record = play_game(white, black)
    assert isinstance(record, GameRecord)
    assert (record.white, record.black) == ("w", "b")
    assert record.result == "1-0"
    assert record.termination == "variant_loss"  # Black to move, king gone
    assert record.plies == 5
    assert uci(record.moves) == ["g1f3", "e7e6", "f3e5", "a7a6", "e5f7"]
    assert record.opening == []
    assert white.new_game_calls == 1 and black.new_game_calls == 1


def test_play_game_black_win_result_string() -> None:
    white = ScriptedPlayer("w", ["e2e3", "a2a3", "h2h3"])
    black = ScriptedPlayer("b", ["g8f6", "f6e4", "e4f2"])
    record = play_game(white, black)
    assert record.result == "0-1"
    assert record.plies == 6


def test_play_game_uses_the_opening() -> None:
    opening = [chess.Move.from_uci(m) for m in ["g1f3", "e7e6"]]
    white = ScriptedPlayer("w", ["f3e5", "e5f7"])
    black = ScriptedPlayer("b", ["a7a6"])
    record = play_game(white, black, opening=opening)
    assert record.result == "1-0"
    assert uci(record.opening) == ["g1f3", "e7e6"]
    # moves = the whole game from the start position, opening included
    assert uci(record.moves) == ["g1f3", "e7e6", "f3e5", "a7a6", "e5f7"]


def test_play_game_detects_threefold_repetition() -> None:
    shuffle_w = ["g1f3", "f3g1"] * 3
    shuffle_b = ["g8f6", "f6g8"] * 3
    record = play_game(ScriptedPlayer("w", shuffle_w), ScriptedPlayer("b", shuffle_b))
    assert record.result == "1/2-1/2"
    assert record.termination == "threefold_repetition"
    # python-chess lets the side to move claim as soon as one of its moves would
    # repeat the position a third time: after 7 plies Black can play Ng8.
    assert record.plies == 7


def test_play_game_max_plies_adjudicates_draw() -> None:
    record = play_game(
        RandomPlayer(seed=5, name="r1"), RandomPlayer(seed=6, name="r2"), max_plies=10
    )
    assert record.plies == 10
    assert record.result == "1/2-1/2"
    assert record.termination == "max_plies"


def test_default_max_plies() -> None:
    assert DEFAULT_MAX_PLIES == 300


def test_play_game_rejects_illegal_move() -> None:
    with pytest.raises(IllegalMoveError):
        play_game(ScriptedPlayer("w", ["e2e5"]), ScriptedPlayer("b", ["e7e6"]))
    assert issubclass(IllegalMoveError, ValueError)


def test_players_see_an_atomic_board_and_cannot_corrupt_the_game() -> None:
    white, black = BoardSpy("w"), BoardSpy("b")
    record = play_game(white, black, max_plies=12)
    assert white.seen_types == {chess.variant.AtomicBoard}
    assert black.seen_types == {chess.variant.AtomicBoard}
    board = new_board()
    for move in record.moves:
        assert move in board.legal_moves
        board.push(move)


def test_random_vs_random_games_are_legal_and_finish() -> None:
    for seed in range(6):
        record = play_game(RandomPlayer(seed, "r1"), RandomPlayer(seed + 100, "r2"))
        assert record.result in {"1-0", "0-1", "1/2-1/2"}
        assert record.plies <= DEFAULT_MAX_PLIES
        board = new_board()
        for move in record.moves:
            board.push(move)
        outcome = board.outcome(claim_draw=True)
        if record.termination == "max_plies":
            assert record.plies == DEFAULT_MAX_PLIES
        else:
            assert outcome is not None and outcome.result() == record.result


# ---------------------------------------------------------------- PGN export


def test_record_to_pgn_round_trips() -> None:
    white = ScriptedPlayer("w", ["g1f3", "f3e5", "e5f7"])
    black = ScriptedPlayer("b", ["e7e6", "a7a6"])
    record = play_game(white, black)
    game = record.to_pgn(round_=3)
    assert isinstance(game, chess.pgn.Game)
    assert game.headers["White"] == "w"
    assert game.headers["Black"] == "b"
    assert game.headers["Result"] == "1-0"
    assert game.headers["Round"] == "3"
    assert game.headers["Variant"] == "Atomic"
    text = str(game)
    reread = chess.pgn.read_game(io.StringIO(text))
    assert reread is not None
    assert isinstance(reread.board(), chess.variant.AtomicBoard)
    assert uci(list(reread.mainline_moves())) == uci(record.moves)
