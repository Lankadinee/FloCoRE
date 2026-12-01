test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid;||HIGH_ph||0||75419||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and p.score >= 1;||HIGH_ph||1||57981||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and p.viewcount <= 1000;||HIGH_ph||2||70059||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and p.commentcount <= 5;||HIGH_ph||3||66346||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 100;||HIGH_ph||4||48274||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 100 and p.score >= 1;||HIGH_ph||5||40373||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 100 and p.viewcount <= 1000;||HIGH_ph||6||44458||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 100 and p.commentcount <= 5;||HIGH_ph||7||41882||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000;||HIGH_ph||8||20977||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000 and p.score >= 1;||HIGH_ph||9||18972||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000 and p.viewcount <= 1000;||HIGH_ph||10||20109||
test_sub_query: select count(*) from posts as p, posthistory as ph, users as u where ph.postid = p.id and ph.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000 and p.commentcount <= 5;||HIGH_ph||11||18048||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid;||MID_cm||12||18114||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and p.score >= 1;||MID_cm||13||14596||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and p.viewcount <= 1000;||MID_cm||14||17227||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and p.commentcount <= 5;||MID_cm||15||10017||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 100;||MID_cm||16||13277||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 100 and p.score >= 1;||MID_cm||17||11383||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 100 and p.viewcount <= 1000;||MID_cm||18||12638||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 100 and p.commentcount <= 5;||MID_cm||19||7241||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000;||MID_cm||20||7155||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000 and p.score >= 1;||MID_cm||21||6610||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000 and p.viewcount <= 1000;||MID_cm||22||7008||
test_sub_query: select count(*) from posts as p, comments as cm, users as u where cm.postid = p.id and cm.userid = u.id and u.id = p.owneruserid and u.reputation >= 1000 and p.commentcount <= 5;||MID_cm||23||3851||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid;||CTRL_vo||24||972||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and p.score >= 0;||CTRL_vo||25||970||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and p.viewcount <= 100000;||CTRL_vo||26||972||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and u.reputation >= 10;||CTRL_vo||27||924||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and u.reputation >= 10 and p.score >= 0;||CTRL_vo||28||922||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and u.reputation >= 10 and p.viewcount <= 100000;||CTRL_vo||29||924||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and u.views <= 5000;||CTRL_vo||30||965||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and u.views <= 5000 and p.score >= 0;||CTRL_vo||31||963||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and u.views <= 5000 and p.viewcount <= 100000;||CTRL_vo||32||965||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and v.votetypeid = 5;||CTRL_vo||33||652||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and v.votetypeid = 5 and p.score >= 0;||CTRL_vo||34||650||
test_sub_query: select count(*) from posts as p, votes as v, users as u where v.postid = p.id and v.userid = u.id and u.id = p.owneruserid and v.votetypeid = 5 and p.viewcount <= 100000;||CTRL_vo||35||652||
