"""Canonical stand-alone success and retirement on a steal, conditioned on all runner destinations."""
MASKS={1:1,5:1,2:2}
def event_code(mask,outs,family,ds,after,runs):
    b=MASKS.get(mask)
    if not b or runs or family not in ('SB','CS','stolen_base','caught_stealing'):return None
    success=family in ('SB','stolen_base')
    target=[-1 if not (mask&(1<<i)) or (not success and outs==2) else i+1 for i in range(3)]
    target[b-1]=b+1 if success else 0
    return ('s' if success else 'f') if tuple(target)==tuple(ds) and after//8==outs+(not success) else None
