"""CPU-only invalidation protocol. Call at a serialized scheduler boundary."""
from ..protocol import SessionError


class VersionBarrier:
    """One object per rank. Binding comes from trusted lifecycle state, never a message."""

    def __init__(self, scheduler, instance_of):
        self.scheduler = scheduler
        self.instance_of = instance_of
        self.unsettled = {}

    def reconcile_fence(self, session, instance, version):
        """CPU only. Replay a failed fence, never replay promotion or replica drop."""
        from ..control import _fence_session_requests
        key = (session, instance)
        mem = self.scheduler.memory
        if (instance is None or self.instance_of(session) != instance
                or type(version) is not int or self.unsettled.get(key) != ("fence", version)
                or mem.get_published_version(session) != version
                or session in mem.publishing or mem.handles(session)
                or getattr(self.scheduler, "forward_stream", None) is not None):
            raise SessionError("No matching CPU fence to reconcile")
        fenced = _fence_session_requests(self.scheduler, session)
        del self.unsettled[key]
        return dict(version=version, fenced=fenced)

    def apply(self, envelope):
        from ..control import _run_audit_control
        sid = envelope["session"]
        action = envelope["action"]
        instance = envelope.get("instance")
        target = envelope.get("version")
        if instance is None or instance != self.instance_of(sid):
            raise SessionError("Unknown or stale session instance")
        if type(target) is not int or target < 0:
            raise SessionError("Missing or invalid publication version")
        mem = self.scheduler.memory
        current = mem.get_published_version(sid)
        if sid in mem.publishing:
            raise SessionError("Local publish in progress")
        key = (sid, instance)
        if key in self.unsettled:
            raise SessionError("Uncertain invalidation; reconcile before acknowledging")
        if action == "publish_confirm":
            if target != current or not mem.handles(sid):
                raise SessionError("Confirmation does not match current owner version")
            if sid not in mem.invalidation_pending:
                return dict(version=current, fenced=[])
        elif action == "publish_echo":
            if target < current:
                raise SessionError("Outdated publication")
            if target == current:
                return dict(version=current, fenced=[])
            if mem.handles(sid):
                raise SessionError("Remote echo cannot advance an owner")
        else:
            raise ValueError("Not a publication message")
        self.unsettled[key] = ("apply", target)
        try:
            if action == "publish_echo" and getattr(self.scheduler, "forward_stream", None) is None:
                from ..control import _fence_session_requests
                applied = mem.echo_publish(sid, target)
                if applied != target:
                    raise SessionError("Echo did not advance")
                self.unsettled[key] = ("fence", target)
                result = dict(version=applied, fenced=_fence_session_requests(self.scheduler, sid))
            else:
                result = _run_audit_control(self.scheduler, envelope)
            if result["version"] != target:
                raise SessionError("Unexpected version after invalidation")
        except BaseException:
            if action == "publish_confirm":
                mem.invalidation_pending.add(sid)
            raise
        del self.unsettled[key]
        return result



class Prefix:
    @staticmethod
    def fanout(owner, peers, session, instance, version):
        """Synchronous CPU harness, explicit peer set. Confirmation follows every ack."""
        envelope = dict(session=session, instance=instance, version=version)
        for peer in peers:
            reply = peer.apply(dict(envelope, action="publish_echo"))
            if reply["version"] != version:
                raise SessionError("Replica did not acknowledge the requested version")
        return owner.apply(dict(envelope, action="publish_confirm"))

    @staticmethod
    def prefix_action(barrier, session, instance, version, *, native_hit, complete_history):
        '''Read-only decision. A native hit must already include the prefix match.'''
        mem = barrier.scheduler.memory
        if instance is None or barrier.instance_of(session) != instance:
            return "reject_instance"
        if (session in mem.publishing or session in mem.invalidation_pending
                or session in mem.pending_commit or (session, instance) in barrier.unsettled):
            return "wait"
        if type(version) is not int or version < 0 or version != mem.get_published_version(session):
            return "reject_version"
        if native_hit is True:
            return "reuse"
        if native_hit is not False:
            return "unknown"
        return "rebuild" if complete_history is True else "history_required"

fanout = Prefix.fanout
prefix_action = Prefix.prefix_action



