"""Optional guard on the completion window. Reads outstanding Commit counts only."""
from finish252 import Finish252
finish = Finish252.finish

class Pressure252:
    Finish252 = Finish252
    finish = finish

    @staticmethod
    def pressure(now,live,offers,extend_ms,decode_ms,limit_ms,*,open_commits,
                 candidate_slots,can_yield=True,spread=True,gap_ms=55.):
        # Conservative demand signal. This is not a physical allocation receipt.
        # At saturation allow native progress, without stealing another slice.
        legal=(can_yield and type(open_commits) is int and type(candidate_slots) is int
               and 0<=open_commits<candidate_slots)
        return Pressure252.finish(now,live,offers,extend_ms,decode_ms,limit_ms,
                      gap_ms=gap_ms,can_yield=legal,spread=spread)

