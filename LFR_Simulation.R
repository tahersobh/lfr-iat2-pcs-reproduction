# LFR / IAT-II PCS -- V4, standalone base R.
# Proposed revised design; no results are hard coded. Source in R >= 4.1.
# MLE, MPS, Bayesian SELF via MCMC and self-normalized importance sampling.
# Parameter names alpha/beta and S match the revised manuscript.
# Run pilot first. Full mode is the default (1000 per scenario). New checkpoints incompatible with V2/V3.
LFR_CONFIG <- list(
  mode = 'full',
  output_dir = file.path(getwd(), 'LFR_IATII_V4'),
  
  seed = 20261113L,
  
  # Monte Carlo simulation
  n_pilot = 50L,
  n_full = 1000L,
  calibration_n = 600L,
  
  t0 = 0.5,
  
  # MCMC settings
  bayes_iter_pilot = 6000L,
  bayes_iter_full = 10000L,
  bayes_burn_pilot = 1000L,
  bayes_burn_full = 2000L,
  bayes_thin = 1L,
  
  # Importance sampling
  is_pilot = 4000L,
  is_full = 8000L,
  is_min_ess = 100,
  
  # Confidence intervals
  mle_interval = 'profile',
  mps_interval = 'profile',
  bootstrap_n = 199L,
  bootstrap_min_success = .9,
  
  # Additional analyses
  run_prior_sensitivity = FALSE,
  
  # Checkpoints
  resume = TRUE,
  chunk_size = 10L,
  
  # Diagnostics
  run_diagnostics = TRUE,
  diagnostic_reps = 1L,
  
  # Tables
  max_scenarios_table = 20L
)
LFR_TRUE <- c(alpha=.60,beta=.40)
LFR_PRIOR <- list(alpha=c(shape=1,rate=1.5),beta=c(shape=1,rate=1.5))
LFR_FLAT <- list(alpha=c(shape=1,rate=0),beta=c(shape=1,rate=0))
LFR_METHODS <- c('MLE','MPS','B_MCMC','B_IS')
LFR_PARAMETERS <- c('alpha','beta','S','h')
logsumexp <- function(x) { m <- max(x); if(!is.finite(m)) return(m); m+log(sum(exp(x-m))) }
valid_par <- function(p) length(p)==2L && all(is.finite(p)) && all(p>=0) && sum(p)>0
H <- function(t,p) p[1]*t+p[2]*t^2/2
S <- function(t,p) exp(-H(t,p))
qLFR <- function(u,p) { z <- -log1p(-u); 2*z/(p[1]+sqrt(p[1]^2+2*p[2]*z)) }
quantities <- function(p,t0) setNames(c(as.numeric(p),S(t0,p),p[1]+p[2]*t0),LFR_PARAMETERS)
removal_plan <- function(n,m,scheme) {
  stopifnot(n>=m,m>=2)
  k <- m-1L; total <- n-m
  if(scheme %in% c('R4','R5')) {
    # Sequential binomial on the remaining removal budget, not all survivors.
    p <- if(scheme=='R4') .05 else .20
    r <- integer(m); left <- total
    for(i in seq_len(k)) {r[i] <- rbinom(1L,left,p); left <- left-r[i]}
    r[m] <- left
  } else {
    u <- seq(0,1,length.out=k)
    w <- switch(scheme,R1=rep(1,k),R2=exp(-4*u),R3=exp(4*u),stop('Bad scheme'))
    v <- total*w/sum(w); r0 <- floor(v); extra <- total-sum(r0)
    if(extra>0) {
      ix <- if(scheme=='R1') floor((seq_len(extra)-.5)*k/extra)+1L else order(-(v-r0),seq_along(v))[seq_len(extra)]
      r0[ix] <- r0[ix]+1L
    }
    r <- c(r0,0L)
  }
  stopifnot(sum(r)==n-m,length(r)==m,all(r>=0)); as.integer(r)
}
simulate_sample <- function(sc,par=LFR_TRUE) {
  n <- sc$n; m <- sc$m; T1 <- sc$T1; T2 <- sc$T2
  stopifnot(valid_par(par),T1>0,T2>=T1)
  R <- removal_plan(n,m,sc$Scheme)
  life <- qLFR(runif(n),par); active <- seq_len(n)
  y <- numeric(); r <- integer()
  for(i in seq_len(m)) {
    id <- active[which.min(life[active])]; x <- life[id]
    if(x>T2) break
    y <- c(y,x); active <- active[active!=id]
    if(i==m) break # terminal removals always go in Rstar
    if(x<=T1) {
      ri <- R[i]; r <- c(r,ri)
      if(ri>0) active <- active[-sample.int(length(active),ri)]
    }
  }
  B <- length(y); A <- length(r); Tstar <- if(B==m) tail(y,1) else T2
  Rstar <- length(active)
  case <- if(B<m) 'III' else if(Tstar<=T1) 'I' else 'II'
  stopifnot(B+sum(r)+Rstar==n,Tstar<=T2,A<=B,
            all(diff(y)>0),if(case=='I') A==m-1L else TRUE)
  D1 <- sum(y)+sum(r*y[seq_len(A)])+Rstar*Tstar
  D2 <- sum(y^2)+sum(r*y[seq_len(A)]^2)+Rstar*Tstar^2
  list(y=y,r=r,A=A,B=B,Tstar=Tstar,Rstar=Rstar,case=case,D1=D1,D2=D2,R=R)
}
# Common time thresholds for all 5 removal schemes at a given (n,m).
# Calibrate using independent balanced-design samples, not MC evaluation samples.
# q1 is a quantile of ordinary progressive completion time; q2 is a quantile
# of adaptive completion with no cap. This targets meaningful case frequencies.
calibrate <- function(n,m,q1,q2,cfg,seed) {
  set.seed(seed); sc <- list(n=n,m=m,Scheme='R1',T1=Inf,T2=Inf)
  a <- replicate(cfg$calibration_n,simulate_sample(sc)$Tstar)
  sc$T1 <- unname(quantile(a,q1));
  b <- replicate(cfg$calibration_n,simulate_sample(sc)$Tstar)
  c(T1=sc$T1,T2=max(unname(quantile(b,q2)),sc$T1*(1+1e-8)))
}
create_design <- function(cfg) {
  d <- read.table(text="Scenario,n,m,Scheme,Group,q1,q2,T1,T2
S01,60,45,R1,Main,0.35,0.8,2.7084353835927724,3.467160407777
S02,60,45,R2,Main,0.35,0.8,2.7084353835927724,3.467160407777
S03,60,45,R3,Main,0.35,0.8,2.7084353835927724,3.467160407777
S04,60,45,R4,Main,0.35,0.8,2.7084353835927724,3.467160407777
S05,60,45,R5,Main,0.35,0.8,2.7084353835927724,3.467160407777
S06,60,30,R1,Main,0.35,0.8,2.0602677527425306,2.757801026342859
S07,60,30,R2,Main,0.35,0.8,2.0602677527425306,2.757801026342859
S08,60,30,R3,Main,0.35,0.8,2.0602677527425306,2.757801026342859
S09,60,30,R4,Main,0.35,0.8,2.0602677527425306,2.757801026342859
S10,60,30,R5,Main,0.35,0.8,2.0602677527425306,2.757801026342859
S11,80,60,R1,Main,0.35,0.8,2.880443218302385,3.6279695079201013
S12,80,60,R2,Main,0.35,0.8,2.880443218302385,3.6279695079201013
S13,80,60,R3,Main,0.35,0.8,2.880443218302385,3.6279695079201013
S14,80,60,R4,Main,0.35,0.8,2.880443218302385,3.6279695079201013
S15,80,60,R5,Main,0.35,0.8,2.880443218302385,3.6279695079201013
S16,80,40,R1,Main,0.35,0.8,2.174705642350163,2.8213823857519134
S17,80,40,R2,Main,0.35,0.8,2.174705642350163,2.8213823857519134
S18,80,40,R3,Main,0.35,0.8,2.174705642350163,2.8213823857519134
S19,80,40,R4,Main,0.35,0.8,2.174705642350163,2.8213823857519134
S20,80,40,R5,Main,0.35,0.8,2.174705642350163,2.8213823857519134
S21,120,90,R1,Main,0.35,0.8,3.0584098260401387,3.6962356272255734
S22,120,90,R2,Main,0.35,0.8,3.0584098260401387,3.6962356272255734
S23,120,90,R3,Main,0.35,0.8,3.0584098260401387,3.6962356272255734
S24,120,90,R4,Main,0.35,0.8,3.0584098260401387,3.6962356272255734
S25,120,90,R5,Main,0.35,0.8,3.0584098260401387,3.6962356272255734
S26,120,60,R1,Main,0.35,0.8,2.3573261039826154,2.9391522631745013
S27,120,60,R2,Main,0.35,0.8,2.3573261039826154,2.9391522631745013
S28,120,60,R3,Main,0.35,0.8,2.3573261039826154,2.9391522631745013
S29,120,60,R4,Main,0.35,0.8,2.3573261039826154,2.9391522631745013
S30,120,60,R5,Main,0.35,0.8,2.3573261039826154,2.9391522631745013
S31,160,120,R1,Main,0.35,0.8,3.189139852124962,3.8551826652266894
S32,160,120,R2,Main,0.35,0.8,3.189139852124962,3.8551826652266894
S33,160,120,R3,Main,0.35,0.8,3.189139852124962,3.8551826652266894
S34,160,120,R4,Main,0.35,0.8,3.189139852124962,3.8551826652266894
S35,160,120,R5,Main,0.35,0.8,3.189139852124962,3.8551826652266894
S36,160,80,R1,Main,0.35,0.8,2.425631506488451,3.0845857085767188
S37,160,80,R2,Main,0.35,0.8,2.425631506488451,3.0845857085767188
S38,160,80,R3,Main,0.35,0.8,2.425631506488451,3.0845857085767188
S39,160,80,R4,Main,0.35,0.8,2.425631506488451,3.0845857085767188
S40,160,80,R5,Main,0.35,0.8,2.425631506488451,3.0845857085767188
S41,80,60,R1,Threshold,0.15,0.6,2.511708867128684,3.1429131786794757
S42,80,40,R1,Threshold,0.15,0.6,1.917361696127644,2.4135784973039947
S43,80,60,R1,Threshold,0.5,0.85,3.038365947108198,3.7121849018636133
S44,80,40,R1,Threshold,0.5,0.85,2.3512940658886183,3.134674776437809
S45,80,60,R1,Threshold,0.65,0.95,3.2714606739353598,4.300962146224071
S46,80,40,R1,Threshold,0.65,0.95,2.6785950423632676,3.752278104051383", sep=",", header=TRUE, stringsAsFactors=FALSE)
  d$fraction <- d$m/d$n
  d$p <- ifelse(d$Scheme=='R4',.05,ifelse(d$Scheme=='R5',.20,NA_real_))
  stopifnot(nrow(d)==46L, !anyDuplicated(d$Scenario), all(d$T1>0), all(d$T1<d$T2)); d
}
loglik <- function(p,s) {
  if(!valid_par(p)) return(-Inf)
  sum(log(p[1]+p[2]*s$y))-p[1]*s$D1-p[2]*s$D2/2
}
# MPS uses observed failure spacings + tail + survival of censored units.
# Objective and derivatives in alpha,beta coordinates.
mps_parts <- function(s) {
  y <- s$y; yp <- c(0,head(y,-1)); X <- cbind(y-yp,(y^2-yp^2)/2)
  a <- seq_len(s$A)
  v <- c(sum(yp)+tail(y,1)+sum(s$r*y[a])+s$Rstar*s$Tstar,
         (sum(yp^2)+tail(y,1)^2+sum(s$r*y[a]^2)+s$Rstar*s$Tstar^2)/2)
  list(X=X,v=v)
}
mps_eval <- function(p,z,what='value') {
  u <- drop(z$X%*%p)
  if(any(u<=0)||any(!is.finite(u))) return(if(what=='value') -Inf else rep(NaN,2))
  if(what=='value') return(sum(log(-expm1(-u)))-sum(z$v*p))
  a <- exp(-u); den <- -expm1(-u)
  if(what=='gradient') return(drop(crossprod(z$X,a/den))-z$v)
  crossprod(z$X,z$X*(a/den^2))
}
fit_classical <- function(s,method) {
  bad <- list(p=c(NA_real_,NA_real_),ok=FALSE,boundary=NA,V=matrix(NA_real_,2,2),objective=NA_real_)
  B <- s$B; if(B==0) return(bad)
  D <- c(s$D1,s$D2/2); y <- s$y
  if(method=='MLE') {
    # Profile using alpha D1 + beta D2/2=B. Exact boundary tests.
    a <- B/D[1]; b <- B/D[2]
    da <- y*b-a
    der <- function(w) sum(da/(a+w*da))
    w <- if(der(0)<=0) 0 else if(der(1)>=0) 1 else uniroot(der,c(0,1),tol=1e-12)$root
    p <- c(a*(1-w),b*w); obj <- loglik(p,s)
    X <- cbind(1,y); J <- crossprod(X,X/(p[1]+p[2]*y)^2)
  } else {
    z <- mps_parts(s); scale <- B/D
    # Concavity: include exact axis optima and compare with constrained fit.
    axis <- function(j) {
      f <- function(v) {p <- c(0,0); p[j] <- v*scale[j]; mps_eval(p,z,'gradient')[j]*scale[j]}
      hi <- 1; while(f(hi)>0 && hi<1e8) hi <- hi*2
      u <- uniroot(f,c(1e-12,hi),tol=1e-12)$root
      p <- c(0,0); p[j] <- u*scale[j]; p
    }
    axes <- lapply(1:2,axis)
    g0 <- mps_eval(axes[[1]],z,'gradient')[2]*scale[2]
    g1 <- mps_eval(axes[[2]],z,'gradient')[1]*scale[1]
    if(g0<=1e-9) p <- axes[[1]] else if(g1<=1e-9) p <- axes[[2]] else {
      f <- function(v) {q <- mps_eval(v*scale,z); if(is.finite(q)) -q else 1e100}
      g <- function(v) {if(sum(v)==0) return(rep(-1e20,2)); -mps_eval(v*scale,z,'gradient')*scale}
      o <- optim(c(.5,.5),f,g,method='L-BFGS-B',lower=c(1e-12,1e-12),control=list(factr=1e4,pgtol=1e-8,maxit=1000))
      if(o$convergence!=0 || max(abs(g(o$par)))>1e-3) return(bad)
      p <- o$par*scale
    }
    obj <- mps_eval(p,z); J <- mps_eval(p,z,'information')
  }
  V <- bad$V; bd <- any(p==0)
  if(!bd && B>=2 && all(is.finite(J))) {
    ev <- eigen(J,symmetric=TRUE,only.values=TRUE)$values
    if(min(ev)>0 && min(ev)/max(ev)>1e-12) V <- tryCatch(solve(J),error=function(e) bad$V)
  }
  list(p=p,ok=TRUE,boundary=bd,V=V,objective=obj)
}
empty_bounds <- function() matrix(NA_real_,4,2,dimnames=list(LFR_PARAMETERS,c('Lower','Upper')))
delta_intervals <- function(f,t0) {
  ans <- empty_bounds(); if(!f$ok||f$boundary||any(!is.finite(f$V))) return(ans)
  p <- f$p; x <- quantities(p,t0); g <- rbind(c(1/p[1],0),c(0,1/p[2]),-c(t0,t0^2/2)/(-expm1(-H(t0,p))),c(1,t0)/x[4])
  v <- rowSums((g%*%f$V)*g); cent <- log(x); cent[3] <- qlogis(x[3]);
  for(i in 1:4) if(is.finite(v[i])&&v[i]>=0&&is.finite(cent[i])) {
    z <- cent[i]+c(-1,1)*qnorm(.975)*sqrt(v[i]); ans[i,] <- if(i==3) plogis(z) else exp(z)
  }; ans
}
# Profile objective intervals, projection of one-dimensional drop set.
# MLE: likelihood-ratio approximation; MPS: objective-drop approximation
# (not a likelihood-ratio theorem for censored MPS). Include axis solutions.
profile_intervals <- function(f,s,method,t0,level=.95,critical=rep(qchisq(level,1),4)) {
  ans <- empty_bounds(); if(!f$ok||s$B==0) return(ans)
  y <- s$y; D <- if(method=='MLE') c(s$D1,s$D2/2) else mps_parts(s)$v; X <- if(method=='MLE') cbind(1,y) else mps_parts(s)$X
  value <- function(p) {u <- drop(X%*%p); if(any(u<=0))return(-Inf); sum(if(method=='MLE') log(u) else log(-expm1(-u)))-sum(D*p)}
  deriv <- function(p,d) {u <- drop(X%*%p); if(any(u<=0))return(Inf); v <- drop(X%*%d); sum(if(method=='MLE') v/u else v*exp(-u)/(-expm1(-u)))-sum(D*d)}
  profile <- function(z,cvec) {
    if(z==0 && all(cvec>0)) return(-Inf)
    if(any(cvec==0)) {
      j <- which(cvec==0); k <- 3L-j; p <- c(0,0); p[k] <- z/cvec[k]; d <- c(0,0); d[j] <- 1
      if(deriv(p,d)<=0) return(value(p))
      hi <- max(1,s$B/D[j]); while(deriv(p+hi*d,d)>0) hi <- 2*hi
      lo <- 0; for(i in 1:32) {mid <- (lo+hi)/2; if(deriv(p+mid*d,d)>0)lo <- mid else hi <- mid}
      return(value(p+((lo+hi)/2)*d))
    }
    if(z<=0) return(-Inf)
    p <- c(0,z/cvec[2]); d <- c(z/cvec[1],-z/cvec[2]); if(deriv(p,d)<=0)return(value(p)); if(deriv(p+d,d)>=0)return(value(p+d))
    lo <- 0; hi <- 1; for(i in 1:32) {mid <- (lo+hi)/2; if(deriv(p+mid*d,d)>0)lo <- mid else hi <- mid}
    value(p+((lo+hi)/2)*d)
  }
  
  C <- rbind(c(1,0),c(0,1),c(t0,t0^2/2),c(1,t0))
  for(j in 1:4) {
    cutoff <- value(f$p)-critical[j]/2
    cvec <- C[j,]; center <- sum(cvec*f$p)
    if(profile(0,cvec)>=cutoff) lower <- 0 else {
      lo <- 0; hi <- center; for(i in 1:32) {mid <- (lo+hi)/2; if(profile(mid,cvec)<cutoff)lo <- mid else hi <- mid}; lower <- (lo+hi)/2
    }
    lo <- center; hi <- max(2*center,.1); while(profile(hi,cvec)>=cutoff) hi <- 2*hi
    for(i in 1:32) {mid <- (lo+hi)/2; if(profile(mid,cvec)>=cutoff)lo <- mid else hi <- mid}; upper <- (lo+hi)/2
    ans[j,] <- if(j==3) exp(-c(upper,lower)) else c(lower,upper)
  }; ans
}
boot_intervals <- function(f,sc,method,cfg) {
  ans <- empty_bounds(); if(!f$ok) return(ans)
  draws <- replicate(cfg$bootstrap_n,tryCatch({z <- fit_classical(simulate_sample(sc,f$p),method); if(z$ok) quantities(z$p,cfg$t0) else rep(NA_real_,4)},error=function(e) rep(NA_real_,4)))
  ok <- colSums(is.finite(draws))==4; if(sum(ok)<max(40,ceiling(cfg$bootstrap_min_success*cfg$bootstrap_n))) return(ans)
  ans[,] <- t(apply(draws[,ok,drop=FALSE],1,quantile,probs=c(.025,.975),names=FALSE)); ans
}
# Posterior kernel includes samples with B=0. Flat prior has rate zero kernel.
prior_parts <- function(s,pr) list(a=c(pr$alpha['shape'],pr$beta['shape']),r=c(s$D1+pr$alpha['rate'],s$D2/2+pr$beta['rate']))
logpost <- function(p,s,pr) { z <- prior_parts(s,pr); if(any(p<=0)||any(!is.finite(p))) return(-Inf); sum(log(p[1]+p[2]*s$y))+sum((z$a-1)*log(p)-z$r*p) }
# Exact finite-mixture reference: stable log elementary symmetric polynomial.
exact_ref <- function(s,pr,t0) {
  z <- prior_parts(s,pr); B <- s$B; lc <- c(0,rep(-Inf,B))
  for(i in seq_along(s$y)) for(j in i:1) lc[j+1L] <- logsumexp(c(lc[j+1L],lc[j]+log(s$y[i])))
  k <- 0:B; a <- z$a[1]+B-k; b <- z$a[2]+k
  lw <- lc+lgamma(a)-a*log(z$r[1])+lgamma(b)-b*log(z$r[2]); w <- exp(lw-logsumexp(lw))
  ea <- sum(w*a/z$r[1]); eb <- sum(w*b/z$r[2]); er <- sum(w*exp(-a*log1p(t0/z$r[1])-b*log1p(t0^2/(2*z$r[2]))))
  setNames(c(ea,eb,er,ea+t0*eb),LFR_PARAMETERS)
}
# MCMC, component-wise random walk on log scale; adaptation only in burn-in.
mcmc <- function(s,pr,init,N,burn,thin) {
  stopifnot(all(init>0),N>burn,thin>=1,(N-burn)%/%thin>=40)
  e <- log(init); target <- function(e) logpost(exp(e),s,pr)+sum(e); lp <- target(e)
  sd <- rep(.12,2); batch <- acc <- c(0,0); win <- 50L; jdraw <- 0L
  draw <- matrix(NA_real_,(N-burn)%/%thin,2)
  for(i in seq_len(N)) {
    for(j in 1:2) {can <- e; can[j] <- e[j]+rnorm(1,sd=sd[j]); v <- target(can)
    if(is.finite(v)&&log(runif(1))<v-lp) {e <- can; lp <- v; if(i<=burn) batch[j] <- batch[j]+1 else acc[j] <- acc[j]+1}}
    if(i<=burn&&i%%win==0) {sd <- sd*exp(pmax(-.2,pmin(.2,batch/win-.40))); batch[] <- 0}
    if(i>burn&&(i-burn)%%thin==0) {jdraw <- jdraw+1L; draw[jdraw,] <- exp(e)}
  }
  list(draw=draw,accept=acc/(N-burn),sd=sd)
}
derived <- function(x,t0) { x <- as.matrix(x); cbind(x,exp(-x[,1]*t0-x[,2]*t0^2/2),x[,1]+t0*x[,2]) }
hpd <- function(x,mass=.95) { x <- sort(x); n <- length(x); k <- ceiling(mass*n); ix <- seq_len(n-k+1L); j <- ix[which.min(x[ix+k-1L]-x[ix])]; c(x[j],x[j+k-1L]) }
weighted_hpd <- function(x,w,mass=.95) {
  stopifnot(length(x)==length(w),all(is.finite(x)),all(is.finite(w)),all(w>=0),sum(w)>0,mass>0,mass<1)
  o <- order(x); x <- x[o]; w <- w[o]/sum(w); n <- length(x)
  cw <- c(0,cumsum(w)); cw[n+1L] <- 1
  ii <- which(cw[seq_len(n)]<=1-mass+1e-14)
  # Monotone two-pointer scan, including both endpoint atoms.
  best <- Inf; ans <- range(x); j <- 1L
  for(i in ii) {
    j <- max(i,j)
    while(j<n && cw[j+1L]-cw[i]<mass-1e-14) j <- j+1L
    if(cw[j+1L]-cw[i]>=mass-1e-14 && x[j]-x[i]<best) {best <- x[j]-x[i]; ans <- c(x[i],x[j])}
  }; ans
}
# Self-normalized IS, independent Gamma product mixture with defensive component.
# Proposal uses approximate allocation of observed failures, NOT the exact reference.
importance <- function(s,pr,M,t0,init) {
  z <- prior_parts(s,pr); mu <- init
  for(i in 1:20) {u <- mu[1]/(mu[1]+mu[2]*s$y); mu <- (z$a+c(sum(u),s$B-sum(u)))/z$r}
  sh <- pmax(.5,(z$a+z$r*mu)/4); ra <- sh/mu
  sh0 <- pmin(1,z$a); ra0 <- pmin(z$r/2,sh0/mu)
  mix <- runif(M)<.85; x <- cbind(rgamma(M,ifelse(mix,sh[1],sh0[1]),rate=ifelse(mix,ra[1],ra0[1])),rgamma(M,ifelse(mix,sh[2],sh0[2]),rate=ifelse(mix,ra[2],ra0[2])))
  if(any(!is.finite(x))||any(x<=0)) stop('Invalid IS draws')
  l1 <- log(.85)+dgamma(x[,1],sh[1],rate=ra[1],log=TRUE)+dgamma(x[,2],sh[2],rate=ra[2],log=TRUE)
  l0 <- log(.15)+dgamma(x[,1],sh0[1],rate=ra0[1],log=TRUE)+dgamma(x[,2],sh0[2],rate=ra0[2],log=TRUE)
  mx <- pmax(l1,l0); lq <- mx+log(exp(l1-mx)+exp(l0-mx))
  lp <- (z$a[1]-1)*log(x[,1])+(z$a[2]-1)*log(x[,2])-z$r[1]*x[,1]-z$r[2]*x[,2]
  for(y in s$y) lp <- lp+log(x[,1]+x[,2]*y)
  lw <- lp-lq; w <- exp(lw-logsumexp(lw)); v <- derived(x,t0)
  list(est=colSums(v*w),ci=t(apply(v,2,function(x) weighted_hpd(x,w))),ess=1/sum(w^2),max_weight=max(w))
}
# ---- Monte Carlo replicate: common data for all algorithms ----
replicate_one <- function(sc,i,cfg,pr) {
  base_seed <- cfg$seed+as.integer(sub('S','',sc$Scenario))*100000L+i
  set.seed(base_seed); s <- simulate_sample(sc); truth <- quantities(LFR_TRUE,cfg$t0)
  ref <- exact_ref(s,pr,cfg$t0)
  bad <- list(p=c(NA_real_,NA_real_),ok=FALSE,boundary=NA,V=matrix(NA_real_,2,2),objective=NA_real_)
  err <- character(); ans <- list(); fits <- list(); times <- rep(NA_real_,4)
  for(j in 1:2) {
    method <- LFR_METHODS[j]; start <- proc.time()[3]
    f <- tryCatch(fit_classical(s,method),error=function(e) {err <<- c(err,paste(method,conditionMessage(e))); bad})
    fits[[method]] <- f
    if(!f$ok) err <- c(err,paste(method,'no finite/verified maximizer'))
    ci <- if(method=='MPS'&&cfg$mps_interval=='bootstrap') {
      set.seed(base_seed+50000000L); tryCatch(boot_intervals(f,sc,method,cfg),error=function(e) {err <<- c(err,conditionMessage(e)); empty_bounds()})
    } else if((method=='MLE'&&cfg$mle_interval=='profile')||(method=='MPS'&&cfg$mps_interval=='profile')) profile_intervals(f,s,method,cfg$t0) else delta_intervals(f,cfg$t0)
    ans[[method]] <- list(est=if(f$ok) quantities(f$p,cfg$t0) else rep(NA_real_,4),ci=ci)
    times[j] <- proc.time()[3]-start
  }
  init <- if(fits$MLE$ok&&all(fits$MLE$p>0)) fits$MLE$p else c(1/s$Tstar,1/s$Tstar^2)
  N <- if(cfg$mode=='full') cfg$bayes_iter_full else cfg$bayes_iter_pilot
  burn <- if(cfg$mode=='full') cfg$bayes_burn_full else cfg$bayes_burn_pilot
  M <- if(cfg$mode=='full') cfg$is_full else cfg$is_pilot
  set.seed(base_seed+30000000L); start <- proc.time()[3]
  mc <- tryCatch(mcmc(s,pr,init,N,burn,cfg$bayes_thin),error=function(e) {err <<- c(err,paste('MCMC',conditionMessage(e))); NULL})
  if(!is.null(mc)) {
    v <- derived(mc$draw,cfg$t0); est <- colMeans(v)
    ans$B_MCMC <- list(est=est,ci=t(apply(v,2,hpd))); times[3] <- proc.time()[3]-start
  } else { ans$B_MCMC <- list(est=rep(NA_real_,4),ci=empty_bounds()); times[3] <- proc.time()[3]-start }
  set.seed(base_seed+40000000L); start <- proc.time()[3]
  IS <- tryCatch(importance(s,pr,M,cfg$t0,init),error=function(e) {err <<- c(err,paste('IS',conditionMessage(e))); NULL})
  if(!is.null(IS)&&IS$ess<cfg$is_min_ess) err <- c(err,'IS effective sample size below threshold; estimate retained and flagged')
  ans$B_IS <- list(est=if(is.null(IS)) rep(NA_real_,4) else IS$est,ci=if(is.null(IS)) empty_bounds() else IS$ci)
  times[4] <- proc.time()[3]-start
  raw <- do.call(rbind,lapply(seq_along(ans),function(j) {
    a <- ans[[j]]; lo <- a$ci[,1]; hi <- a$ci[,2]; ok <- is.finite(a$est); valid <- ok&is.finite(lo)&is.finite(hi)&hi>=lo
    data.frame(Scenario=sc$Scenario,Replicate=i,Method=names(ans)[j],Parameter=LFR_PARAMETERS,True=as.numeric(truth),Estimate=as.numeric(a$est),Lower=lo,Upper=hi,Successful=ok,Interval_valid=valid,Covered=valid&lo<=truth&hi>=truth,Length=ifelse(valid,hi-lo,NA_real_),Exact_Bayes=if(j>=3) as.numeric(ref) else NA_real_,Elapsed=times[j],stringsAsFactors=FALSE)
  }))
  objective <- do.call(rbind,lapply(names(fits),function(m) {
    f <- fits[[m]]; trueobj <- if(m=='MLE') loglik(LFR_TRUE,s) else if(s$B>0) mps_eval(LFR_TRUE,mps_parts(s)) else NA_real_
    data.frame(Scenario=sc$Scenario,Replicate=i,Method=m,Successful=f$ok,Boundary=f$boundary,Alpha_zero=if(f$ok) f$p[1]==0 else NA,Beta_zero=if(f$ok) f$p[2]==0 else NA,Objective=f$objective,True_objective=trueobj,Gap=f$objective-trueobj)
  }))
  diag <- data.frame(Scenario=sc$Scenario,Replicate=i,Accept_alpha=if(is.null(mc)) NA_real_ else mc$accept[1],Accept_beta=if(is.null(mc)) NA_real_ else mc$accept[2],IS_ESS=if(is.null(IS)) NA_real_ else IS$ess,IS_ESS_fraction=if(is.null(IS)) NA_real_ else IS$ess/M,IS_max_weight=if(is.null(IS)) NA_real_ else IS$max_weight,IS_low_ESS=if(is.null(IS)) NA else IS$ess<cfg$is_min_ess)
  cases <- data.frame(Scenario=sc$Scenario,Replicate=i,Case=s$case,A=s$A,B=s$B,Rstar=s$Rstar,Tstar=s$Tstar,Planned_R=paste(s$R,collapse=','),Actual_interim_R=paste(s$r,collapse=','),Unit_count_ok=s$B+sum(s$r)+s$Rstar==sc$n)
  list(raw=raw,cases=cases,objective=objective,diagnostics=diag,errors=if(length(err)) data.frame(Scenario=sc$Scenario,Replicate=i,Message=err) else NULL)
}
# Explicit failure denominator: CP_all includes invalid/missing intervals as noncoverage.
# AIL and point errors are conditional on successful output; rates are exported separately.
safe_mean <- function(x) if(any(is.finite(x))) mean(x[is.finite(x)]) else NA_real_
summary_metrics <- function(raw,design,nrep) {
  do.call(rbind,lapply(seq_len(nrow(design)),function(i) do.call(rbind,lapply(LFR_PARAMETERS,function(p) do.call(rbind,lapply(LFR_METHODS,function(m) {
    z <- raw[raw$Scenario==design$Scenario[i]&raw$Parameter==p&raw$Method==m,,drop=FALSE]; ok <- z$Successful&is.finite(z$Estimate); e <- z$Estimate[ok]-z$True[ok]; iv <- z$Interval_valid; covered <- sum(z$Covered[iv],na.rm=TRUE)
    data.frame(Scenario=design$Scenario[i],Parameter=p,Method=m,Attempted=nrep,Success=sum(ok),Success_rate=sum(ok)/nrep,Valid_intervals=sum(iv),Interval_rate=sum(iv)/nrep,Mean=safe_mean(z$Estimate[ok]),Bias=safe_mean(e),RMSE=sqrt(safe_mean(e^2)),MSE=safe_mean(e^2),MRAB=safe_mean(abs(e)/abs(z$True[ok])),AIL=safe_mean(z$Length[iv]),CP_all=covered/nrep,CP_valid=if(sum(iv)>0) covered/sum(iv) else NA_real_,Numerical_RMSE=sqrt(safe_mean((z$Estimate[ok]-z$Exact_Bayes[ok])^2)),Elapsed=safe_mean(z$Elapsed))
  }))))))
}
# Diagnostics: four independently initialized chains; retained draws only.
# ESS_chain_sum is a sum of chainwise estimates. Optional posterior package adds rank-normalized bulk/tail ESS.
ess <- function(x) {
  n <- length(x); if(n<40||var(x)<=0) return(NA_real_)
  a <- as.numeric(acf(x,lag.max=n-1L,plot=FALSE)$acf)[-1]; k <- length(a)%/%2L
  v <- a[2*seq_len(k)-1]+a[2*seq_len(k)]; z <- which(v<=0)
  if(length(z)) v <- head(v,z[1]-1L)
  min(n,n/max(1,1+2*sum(cummin(v))))
}
split_rhat <- function(x) {
  h <- nrow(x)%/%2L; z <- cbind(x[seq_len(h),,drop=FALSE],tail(x,h)); W <- mean(apply(z,2,var))
  if(W<=0) return(NA_real_); sqrt((h-1)/h+var(colMeans(z))/W)
}
rank_rhat <- function(x) {
  norm <- function(z) matrix(qnorm((rank(as.numeric(z),ties.method='average')-.375)/(length(z)+.25)),nrow(z),ncol(z))
  max(split_rhat(norm(x)),split_rhat(norm(abs(x-median(x)))))
}
geweke <- function(x) {
  spectral <- function(y) { a <- as.numeric(acf(y,type='covariance',lag.max=min(100L,floor(sqrt(length(y)))),plot=FALSE)$acf); L <- length(a)-1L; max(.01*a[1],a[1]+2*sum((1-seq_len(L)/(L+1))*a[-1])) }
  a <- head(x,floor(.1*length(x))); b <- tail(x,floor(.5*length(x)))
  (mean(a)-mean(b))/sqrt(spectral(a)/length(a)+spectral(b)/length(b))
}
check_chains <- function(sc,cfg,pr,path=NULL) {
  sid <- as.integer(sub('S','',sc$Scenario)); set.seed(cfg$seed+60000000L+sid)
  s <- simulate_sample(sc); base <- c(1/s$Tstar,1/s$Tstar^2); ref <- exact_ref(s,pr,cfg$t0)
  N <- if(cfg$mode=='full') cfg$bayes_iter_full else cfg$bayes_iter_pilot
  burn <- if(cfg$mode=='full') cfg$bayes_burn_full else cfg$bayes_burn_pilot
  fits <- lapply(1:4,function(j) {set.seed(cfg$seed+61000000L+sid*10L+j-1L); mcmc(s,pr,base*exp(c(-1,1)*(j-2.5)),N,burn,cfg$bayes_thin)})
  ch <- lapply(fits,function(f) derived(f$draw,cfg$t0)); pooled <- do.call(rbind,ch); truth <- quantities(LFR_TRUE,cfg$t0)
  records <- do.call(rbind,lapply(1:4,function(j) {x <- do.call(cbind,lapply(ch,function(z) z[,j])); ne <- sum(apply(x,2,ess)); data.frame(Scenario=sc$Scenario,Case=s$case,B=s$B,Parameter=LFR_PARAMETERS[j],Truth=truth[j],Posterior_mean=mean(x),Exact=ref[j],Rank_split_Rhat=rank_rhat(x),ESS_chain_sum=ne,MCSE=sd(as.numeric(x))/sqrt(ne),Geweke_max_abs=max(abs(apply(x,2,geweke))),Accept_alpha=mean(sapply(fits,function(f)f$accept[1])),Accept_beta=mean(sapply(fits,function(f)f$accept[2])))}))
  # Optional modern rank-normalized diagnostics (matrix: iterations x chains).
  # Base-R chainwise ESS remains separately labelled if posterior is unavailable.
  records$Bulk_ESS <- records$Tail_ESS <- NA_real_
  records$Modern_MCSE <- NA_real_
  if(requireNamespace('posterior',quietly=TRUE)) {
    for(j in 1:4) {
      x <- do.call(cbind,lapply(ch,function(z) z[,j]))
      records$Rank_split_Rhat[j] <- posterior::rhat(x)
      records$Bulk_ESS[j] <- posterior::ess_bulk(x)
      records$Tail_ESS[j] <- posterior::ess_tail(x)
      records$Modern_MCSE[j] <- posterior::mcse_mean(x)
    }
  }
  records$Criteria_pass <- with(records,Rank_split_Rhat<1.01 & Bulk_ESS>=400 & Tail_ESS>=400)
  if(!is.null(path)) {
    saveRDS(list(chains=ch,exact=ref,truth=truth,acceptance=lapply(fits,`[[`,'accept')),file.path(path,paste0('Chains_',sc$Scenario,'.rds')))
    pdf(file.path(path,paste0('Diagnostics_',sc$Scenario,'.pdf')),width=13,height=8)
    old <- par(mfrow=c(3,4),mar=c(3.2,3.2,2.3,.5),oma=c(0,0,2,0),cex=.85); cols <- c('#2b638b','#ac5b32','#248477','#80558c'); labels <- list(expression(alpha),expression(beta),bquote(S(.(cfg$t0))),bquote(h(.(cfg$t0))))
    for(j in 1:4) { x <- do.call(cbind,lapply(ch,function(z)z[,j])); matplot(x,type='l',lty=1,col=adjustcolor(cols,.55),lwd=.4,xlab='Retained iteration',ylab='',main=bquote(paste("Trace: ",.(labels[[j]])))); if(j==1)legend('topright',legend=paste('Chain',1:4),col=cols,lty=1,bty='n',cex=.7) }
    for(j in 1:4) { x <- pooled[,j]; h <- hpd(x); de <- density(x); plot(de,col=cols[j],lwd=2,xlab='',main=bquote(paste("Posterior: ",.(labels[[j]])))); abline(v=truth[j],lty=3); abline(v=ref[j],lty=2); abline(v=h,col=cols[j],lty=3); if(j==1)legend('topright',legend=c('Truth','Exact mean','95% shortest interval'),lty=c(3,2,3),col=c('black','black',cols[j]),bty='n',cex=.65) }
    for(j in 1:4) { x <- do.call(cbind,lapply(ch,function(z)z[,j])); rm <- apply(x,2,function(z)cumsum(z)/seq_along(z)); matplot(rm,type='l',lty=1,col=cols,xlab='Retained iteration',ylab='',main=bquote(paste("Running mean: ",.(labels[[j]])))); abline(h=ref[j],lty=2); if(j==1)legend('topright',legend='Exact posterior mean',lty=2,bty='n',cex=.7) }
    mtext(sprintf('%s: n=%d, m=%d, %s, Case %s, B=%d | four chains, %d retained each',sc$Scenario,sc$n,sc$m,sc$Scheme,s$case,s$B,nrow(ch[[1]])),outer=TRUE,font=2); par(old); dev.off()
  }; records
}
# ---- compact LaTeX tables: no repeated n/m/R on paired rows ----
fmt <- function(x,d=4) if(length(x)==1L&&is.finite(x)) formatC(x,format='f',digits=d) else '--'
tex_row <- function(x,star=FALSE) paste0(paste(x,collapse=' & '),if(star) ' \\\\*' else ' \\\\')
tex_head <- function(start,width,count) vapply(seq_len(count),function(i) sprintf('\\cmidrule(lr){%d-%d}',start+(i-1)*width,start+i*width-1),character(1))
tex_names <- c(alpha='$\\alpha$',beta='$\\beta$',S='$S(0.5)$',h='$h(0.5)$')
write_tables <- function(metrics,design,path,cfg) {
  tex_names['S'] <- sprintf('$S(%g)$',cfg$t0); tex_names['h'] <- sprintf('$h(%g)$',cfg$t0)
  out <- character(); labels <- c('MLE','MPS','B-MCMC','B-IS'); intlabels <- c('MLE','MPS','MCMC-HPD','IS-HPD'); im <- LFR_METHODS
  val <- function(sc,p,m,met) { z <- metrics[metrics$Scenario==sc&metrics$Parameter==p&metrics$Method==m,,drop=FALSE]; fmt(z[[met]],if(met=='CP_all') 3 else 4) }
  begin <- function(caption,label,spec) c('\\begin{table}[H]','\\simtabstyle',paste0('\\caption{',caption,'}'),paste0('\\label{',label,'}'),'\\begin{adjustbox}{max totalsize={\\linewidth}{0.90\\textheight}}',paste0('\\begin{tabular}{',spec,'}'),'\\toprule')
  end <- c('\\bottomrule','\\end{tabular}','\\end{adjustbox}','\\end{table}','')
  multi <- function(labels,w) sprintf('\\multicolumn{%d}{c}{%s}',w,labels)
  blocks <- split(seq_len(nrow(design)),ifelse(design$Group=='Main',paste0('Main_',ifelse(design$n<=80,'small','large')),'Threshold'))
  for(nm in intersect(c('Main_small','Main_large','Threshold'),names(blocks))) {
    ids0 <- blocks[[nm]]; chunks <- split(ids0,ceiling(seq_along(ids0)/cfg$max_scenarios_table))
    for(bi in seq_along(chunks)) {
      ids <- chunks[[bi]]; tag <- paste0(nm,'_',bi); sensitivity <- nm=='Threshold'; lead <- if(sensitivity) c('$n$','$m$','$\\mathbf{R}$','Pair') else c('$n$','$m$','$\\mathbf{R}$'); L <- length(lead)
      sclead <- function(sc) c(sc$n,sc$m,sc$Scheme,if(sensitivity) paste0('Q',match(sc$q1,c(.15,.50,.65))) else NULL)
      title <- if(sensitivity) 'threshold sensitivity' else paste0('$n=',paste(unique(design$n[ids]),collapse=','),'$')
      for(kind in c('parameters','functions','intervals')) {
        if(kind!='intervals') {
          ps <- if(kind=='parameters') c('alpha','beta') else c('S','h')
          t <- begin(paste0('Point estimation of ',if(kind=='parameters') 'LFR parameters' else sprintf('reliability and hazard at $t_0=%g$',cfg$t0),' (',title,'). MRAB is a proportion.'),paste0('tab:lfr_',kind,'_',tag),paste0('@{}',strrep('c',L+1),'*{4}{rrr}@{}'))
          t <- c(t,tex_row(c(lead,'Est.',multi(labels,3))),tex_head(L+2,3,4),tex_row(c(rep('',L+1),rep(c('Bias','RMSE','MRAB'),4))),'\\midrule')
          for(ix in ids) { sc <- design[ix,]; for(j in 1:2) { p <- ps[j]; cells <- unlist(lapply(LFR_METHODS,function(m)sapply(c('Bias','RMSE','MRAB'),function(k)val(sc$Scenario,p,m,k)))); t <- c(t,tex_row(c(if(j==1) sclead(sc) else rep('',L),tex_names[p],cells),j==1)) }; if(ix!=tail(ids,1)) t <- c(t,'\\hline') }
        } else {
          t <- begin(paste0('Interval estimation for LFR parameters and reliability characteristics (',title,'). CP is unconditional coverage. MLE: ',if(cfg$mle_interval=='profile') 'profile likelihood' else 'log/logit delta', '; MPS: ',if(cfg$mps_interval=='bootstrap') 'percentile bootstrap.' else if(cfg$mps_interval=='profile') 'profile-spacing approximation.' else 'local curvature approximation.'),paste0('tab:lfr_intervals_',tag),paste0('@{}',strrep('c',L),'c*{4}{rr}c*{4}{rr}@{}'))
          t <- c(t,tex_row(c(lead,'\\multicolumn{9}{c}{Parameters}','\\multicolumn{9}{c}{Reliability and hazard}')),sprintf('\\cmidrule(lr){%d-%d}',L+1,L+9),sprintf('\\cmidrule(lr){%d-%d}',L+10,L+18),tex_row(c(rep('',L),'Est.',multi(intlabels,2),'Est.',multi(intlabels,2))),tex_head(L+2,2,4),tex_head(L+11,2,4),tex_row(c(rep('',L),'',rep(c('AIL','CP$_{\\rm all}$'),4),'',rep(c('AIL','CP$_{\\rm all}$'),4))),'\\midrule')
          for(ix in ids) {sc <- design[ix,]; for(j in 1:2) { cells <- unlist(lapply(list(c('alpha','beta')[j],c('S','h')[j]),function(p)c(tex_names[p],unlist(lapply(im,function(m)sapply(c('AIL','CP_all'),function(k)val(sc$Scenario,p,m,k))))))); t <- c(t,tex_row(c(if(j==1) sclead(sc) else rep('',L),cells),j==1)) }; if(ix!=tail(ids,1)) t <- c(t,'\\hline') }
        }; out <- c(out,t,end)
      }
    }
  }; writeLines(out,path,useBytes=TRUE)
}
# ---- runner and separate output directories for prior sensitivity ----
bind <- function(x) { x <- Filter(function(z)!is.null(z)&&nrow(z)>0,x); if(length(x)) do.call(rbind,x) else data.frame() }
run_study <- function(cfg=LFR_CONFIG,design=create_design(cfg),pr=LFR_PRIOR,prior_name='Gamma') {
  stopifnot(cfg$mode%in%c('pilot','full'),cfg$mps_interval%in%c('profile','curvature','bootstrap'),cfg$mle_interval%in%c('profile','delta'),cfg$t0>0,cfg$chunk_size>0)
  N <- if(cfg$mode=='full') cfg$n_full else cfg$n_pilot; path <- file.path(cfg$output_dir,cfg$mode,prior_name); dir.create(path,recursive=TRUE,showWarnings=FALSE)
  write.csv(design,file.path(path,'Scenario_design.csv'),row.names=FALSE); saveRDS(list(config=cfg,prior=pr,truth=LFR_TRUE,design=design),file.path(path,'Settings.rds'))
  all <- list(); types <- c('raw','cases','objective','diagnostics','errors')
  for(j in seq_len(nrow(design))) {
    sc <- design[j,,drop=FALSE]; ck <- file.path(path,paste0(sc$Scenario,'.rds')); sig <- list(version='V4.0',scenario=sc,truth=LFR_TRUE,prior=pr,config=cfg)
    parts <- list(); nextrep <- 1L
    if(cfg$resume&&file.exists(ck)) { old <- readRDS(ck); if(!identical(old$signature,sig)) stop('Incompatible checkpoint: ',ck); parts <- old$parts; nextrep <- old$nextrep }
    cat(sc$Scenario,' start ',nextrep,' / ',N,'\n',sep='')
    if(nextrep<=N) for(i in seq.int(nextrep,N)) {
      parts[[i]] <- tryCatch(replicate_one(sc,i,cfg,pr),error=function(e) list(errors=data.frame(Scenario=sc$Scenario,Replicate=i,Message=conditionMessage(e))))
      if(i%%cfg$chunk_size==0||i==N) atomic_save(list(signature=sig,parts=parts,nextrep=i+1L),ck)
    }; all[[j]] <- parts
  }
  all <- unlist(all,recursive=FALSE); z <- setNames(lapply(types,function(k)bind(lapply(all,`[[`,k))),types)
  if(!nrow(z$raw)) stop('No estimates produced; inspect checkpoints')
  met <- summary_metrics(z$raw,design,N)
  for(k in names(z)) write.csv(z[[k]],file.path(path,paste0(k,'.csv')),row.names=FALSE)
  write.csv(met,file.path(path,'MC_summary.csv'),row.names=FALSE)
  cases <- do.call(rbind,lapply(design$Scenario,function(id){x <- z$cases[z$cases$Scenario==id,,drop=FALSE]; data.frame(Scenario=id,Attempted=N,Generated=nrow(x),Case_I=sum(x$Case=='I'),Case_II=sum(x$Case=='II'),Case_III=sum(x$Case=='III'),B0=sum(x$B==0),B1=sum(x$B==1),Mean_B=safe_mean(x$B))}))
  write.csv(cases,file.path(path,'Case_frequencies.csv'),row.names=FALSE)
  if(nrow(z$objective)) { o <- bind(lapply(split(z$objective,list(z$objective$Scenario,z$objective$Method),drop=TRUE),function(x)data.frame(Scenario=x$Scenario[1],Method=x$Method[1],Attempted=N,Success=sum(x$Successful),Boundary=sum(x$Boundary,na.rm=TRUE),Alpha_zero=sum(x$Alpha_zero,na.rm=TRUE),Beta_zero=sum(x$Beta_zero,na.rm=TRUE),Objective_below_truth=sum(x$Gap < -1e-6,na.rm=TRUE)))); write.csv(o,file.path(path,'Boundary_summary.csv'),row.names=FALSE) }
  if(nrow(z$diagnostics)) { d <- bind(lapply(split(z$diagnostics,z$diagnostics$Scenario),function(x)data.frame(Scenario=x$Scenario[1],Mean_accept_alpha=safe_mean(x$Accept_alpha),Mean_accept_beta=safe_mean(x$Accept_beta),SD_accept_alpha=sd(x$Accept_alpha,na.rm=TRUE),SD_accept_beta=sd(x$Accept_beta,na.rm=TRUE),Mean_IS_ESS=safe_mean(x$IS_ESS),Low_ESS=sum(x$IS_low_ESS,na.rm=TRUE)))); write.csv(d,file.path(path,'Algorithm_diagnostics.csv'),row.names=FALSE) }
  if(cfg$run_diagnostics) { ids <- which(design$Scenario %in% c('S04','S40')); if(length(ids)) { d <- bind(lapply(ids,function(j)check_chains(design[j,,drop=FALSE],cfg,pr,path))); write.csv(d,file.path(path,'Multichain_diagnostics.csv'),row.names=FALSE) } }
  keys <- unique(design[,c('n','m','q1','q2','T1','T2','Group','Scheme')])
  keytex <- c('\\begin{table}[H]','\\simtabstyle','\\caption{Time thresholds used in the simulation. Q1--Q3 denote the threshold-sensitivity settings.}','\\label{tab:lfr_thresholds}','\\begin{tabular}{@{}cccrrrr@{}}','\\toprule',tex_row(c('$n$','$m$','Design','$q_1$','$q_2$','$T_1$','$T_2$')),'\\midrule')
  for(j in seq_len(nrow(keys))) {k <- keys[j,]; keytex <- c(keytex,tex_row(c(k$n,k$m,if(k$Group=='Main') k$Scheme else paste0('Q',match(k$q1,c(.15,.50,.65))),fmt(k$q1,2),fmt(k$q2,2),fmt(k$T1),fmt(k$T2))))}
  keytex <- c(keytex,'\\bottomrule','\\end{tabular}','\\end{table}')
  writeLines(keytex,file.path(path,'Threshold_table.tex'))
  # Compact per-scenario diagnostic table, sorted by design; failure count remains visible.
  ct <- c('\\begin{table}[H]','\\simtabstyle','\\caption{Observed censoring cases and boundary frequencies (counts).}','\\label{tab:lfr_case_boundary}','\\begin{adjustbox}{max totalsize={\\linewidth}{0.90\\textheight}}','\\begin{tabular}{@{}crrrrrrrrr@{}}','\\toprule',tex_row(c('Code','I','II','III','$B=0$','$B=1$','Missing','MLE bd.','MPS bd.','Rep.')),'\\midrule')
  for(j in seq_len(nrow(cases))) {k <- cases[j,]; bc <- function(m) sum(z$objective$Boundary[z$objective$Scenario==k$Scenario & z$objective$Method==m],na.rm=TRUE); ct <- c(ct,tex_row(c(k$Scenario,k$Case_I,k$Case_II,k$Case_III,k$B0,k$B1,k$Attempted-k$Generated,bc('MLE'),bc('MPS'),k$Attempted)))}
  ct <- c(ct,'\\bottomrule','\\end{tabular}','\\end{adjustbox}','\\end{table}')
  writeLines(ct,file.path(path,'Case_boundary_table.tex'))
  write_tables(met,design,file.path(path,'Paper_tables.tex'),cfg)
  # Compact computational-accuracy table: means over configuration-specific measures.
  alg <- c('\\begin{table}[H]','\\simtabstyle',
           '\\caption{Average numerical RMSE relative to the exact posterior mean, and average elapsed computation time per dataset.}',
           '\\label{tab:lfr_numerical_accuracy}','\\begin{tabular}{@{}crrrr@{}}','\\toprule',
           tex_row(c('Quantity','MCMC RMSE','IS RMSE','MCMC time (s)','IS time (s)')),'\\midrule')
  for(q in LFR_PARAMETERS) {
    a <- met[met$Parameter==q&met$Method=='B_MCMC',]; b <- met[met$Parameter==q&met$Method=='B_IS',]
    alg <- c(alg,tex_row(c(tex_names[q],fmt(safe_mean(a$Numerical_RMSE),6),fmt(safe_mean(b$Numerical_RMSE),6),fmt(safe_mean(a$Elapsed),4),fmt(safe_mean(b$Elapsed),4))))
  }
  writeLines(c(alg,'\\bottomrule','\\end{tabular}','\\end{table}'),file.path(path,'Numerical_accuracy.tex'))
  if(nrow(z$diagnostics)) {
    lines <- character()
    for(start in seq.int(1,nrow(design),by=24L)) {
      lines <- c(lines,'\\begin{table}[H]','\\simtabstyle','\\caption{Mean component-wise acceptance rates and importance sampling diagnostics.}',paste0('\\label{tab:lfr_alg_',start,'}'),'\\begin{tabular}{@{}crrrrr@{}}','\\toprule',tex_row(c('Code','Accept $\\alpha$','Accept $\\beta$','IS ESS','Max weight','ESS below 100')),'\\midrule')
      for(j in start:min(start+23,nrow(design))) {
        a <- z$diagnostics[z$diagnostics$Scenario==design$Scenario[j],]
        lines <- c(lines,tex_row(c(design$Scenario[j],fmt(safe_mean(a$Accept_alpha),3),fmt(safe_mean(a$Accept_beta),3),fmt(safe_mean(a$IS_ESS),1),fmt(safe_mean(a$IS_max_weight),4),sum(a$IS_low_ESS,na.rm=TRUE))))
      }
      lines <- c(lines,'\\bottomrule','\\end{tabular}','\\end{table}')
    }
    writeLines(lines,file.path(path,'Algorithm_table.tex'))
  }
  dgfile <- file.path(path,'Multichain_diagnostics.csv')
  if(cfg$run_diagnostics && file.exists(dgfile)) {
    a <- read.csv(dgfile); lines <- c('\\begin{table}[H]','\\simtabstyle','\\caption{Four-chain convergence diagnostics for two representative datasets.}', '\\label{tab:lfr_extended_diagnostics}','\\begin{adjustbox}{max width=\\linewidth}','\\begin{tabular}{@{}ccrrrrrr@{}}','\\toprule',tex_row(c('Code','Quantity','Mean','Exact mean','$\\widehat R$','Bulk ESS','Tail ESS','MCSE')),'\\midrule')
    for(j in seq_len(nrow(a))) lines <- c(lines,tex_row(c(a$Scenario[j],tex_names[a$Parameter[j]],fmt(a$Posterior_mean[j]),fmt(a$Exact[j]),fmt(a$Rank_split_Rhat[j]),fmt(a$Bulk_ESS[j],0),fmt(a$Tail_ESS[j],0),fmt(a$Modern_MCSE[j],5))))
    writeLines(c(lines,'\\bottomrule','\\end{tabular}','\\end{adjustbox}','\\end{table}'),file.path(path,'Extended_diagnostics.tex'))
  }
  saveRDS(list(raw=z,metrics=met,design=design,config=cfg,prior=pr),file.path(path,'Study_complete.rds'))
  invisible(list(raw=z,metrics=met,design=design,path=path))
}
self_test <- function() {
  stopifnot(abs(S(qLFR(.97,LFR_TRUE),LFR_TRUE)-.03)<1e-12)
  set.seed(19); for(scheme in paste0('R',1:5)) for(i in 1:10) {
    sc <- list(n=60,m=30,Scheme=scheme,T1=.4,T2=1.5); s <- simulate_sample(sc); stopifnot(s$B+sum(s$r)+s$Rstar==60,s$A<=s$B,s$Tstar<=1.5)
    if(s$B>0) {f <- fit_classical(s,'MLE'); stopifnot(f$ok,loglik(f$p,s)>=loglik(LFR_TRUE,s)-1e-7); g <- fit_classical(s,'MPS'); if(g$ok) stopifnot(g$objective>=mps_eval(LFR_TRUE,mps_parts(s))-1e-6)}
    ex <- exact_ref(s,LFR_PRIOR,.5); stopifnot(all(is.finite(ex)),ex[3]>0,ex[3]<1)
  }
  # Explicit zero-failure posterior remains proper; classical fit is unavailable.
  s <- list(y=numeric(),r=integer(),A=0L,B=0L,Tstar=1,Rstar=60,D1=60,D2=60)
  stopifnot(!fit_classical(s,'MLE')$ok,all(is.finite(exact_ref(s,LFR_FLAT,.5))))
  stopifnot(all(hpd(1:100,.95)==c(1,95)),all(weighted_hpd(1:100,rep(.01,100))==c(1,95)))
  invisible(TRUE)
}
# Loading this file only defines functions.
# Example: Sys.setenv(LFR_RUN='0'); source('LFR_IATII_Binomial_IS_V4.R')
# LFR_CONFIG$mode <- 'full'; LFR_CONFIG$run_prior_sensitivity <- TRUE
# LFR_CONFIG$mps_interval <- 'bootstrap'; design <- create_design(LFR_CONFIG)
# result <- run_study(LFR_CONFIG,design)
# sensitivity <- run_study(LFR_CONFIG,design,LFR_FLAT,'Flat')
# ===== Reviewer extensions =====
ROOT <- file.path(getwd(),'LFR_final_results')
atomic_save <- function(x,path) { tmp <- paste0(path,'.tmp'); saveRDS(x,tmp); if(!file.rename(tmp,path)) stop('Checkpoint rename failed: ',path) }
# Exact posterior sampling: independent draws, not MCMC or IS.
posterior_draw <- function(s,pr,N) {
  z <- prior_parts(s,pr); B <- s$B; lc <- c(0,rep(-Inf,B))
  for(i in seq_along(s$y)) for(j in i:1) lc[j+1L] <- logsumexp(c(lc[j+1L],lc[j]+log(s$y[i])))
  k <- 0:B; a <- z$a[1]+B-k; b <- z$a[2]+k
  lw <- lc+lgamma(a)-a*log(z$r[1])+lgamma(b)-b*log(z$r[2]); w <- exp(lw-logsumexp(lw))
  j <- sample.int(B+1L,N,replace=TRUE,prob=w)
  cbind(rgamma(N,a[j],rate=z$r[1]),rgamma(N,b[j],rate=z$r[2]))
}
priors <- list(Original=LFR_PRIOR,Flat=LFR_FLAT,Weak=list(alpha=c(shape=1,rate=.5),beta=c(shape=1,rate=.5)),Misspecified=list(alpha=c(shape=9,rate=3),beta=c(shape=9,rate=3)))
# Constrained profile objective at fixed linear functional c'p=z.
profile_at <- function(s,method,c,z) {
  obj <- function(p) if(method=='MLE') loglik(p,s) else mps_eval(p,mps_parts(s))
  if(z==0 && all(c>0)) return(-Inf)
  if(any(c==0)) {
    j <- which(c==0); k <- 3L-j; p <- numeric(2); p[k] <- z/c[k]
    f <- function(u) {p[j] <- u; obj(p)}
    hi <- max(1,s$B/c(s$D1,s$D2/2)[j]); while(f(hi*2)>f(hi)) hi <- hi*2
    return(max(f(0),f(hi),optimize(f,c(0,hi*2),maximum=TRUE)$objective))
  }
  f <- function(u) obj(c(z*u/c[1],z*(1-u)/c[2]))
  max(f(0),f(1),optimize(f,c(0,1),maximum=TRUE)$objective)
}
boot_cal <- function(f,sc,method,cfg) {
  if(!f$ok) return(list(ci=empty_bounds(),critical=rep(NA_real_,4),success=0L))
  C <- rbind(c(1,0),c(0,1),c(cfg$t0,cfg$t0^2/2),c(1,cfg$t0)); z <- drop(C%*%f$p)
  vals <- replicate(cfg$bootstrap_n,tryCatch({s <- simulate_sample(sc,f$p); g <- fit_classical(s,method); if(!g$ok) stop('fit'); pmax(0,2*(g$objective-vapply(1:4,function(j)profile_at(s,method,C[j,],z[j]),0.0)))},error=function(e)rep(NA_real_,4)))
  ok <- colSums(is.finite(vals))==4; if(sum(ok)<ceiling(.9*cfg$bootstrap_n)) return(list(ci=empty_bounds(),critical=rep(NA_real_,4),success=sum(ok)))
  crit <- apply(vals[,ok,drop=FALSE],1,quantile,.95,names=FALSE,type=8)
  list(critical=crit,success=sum(ok))
}
metric_rows <- function(s,sc,i,method,est,ci,truth) {
  valid <- is.finite(ci[,1])&is.finite(ci[,2])&ci[,2]>=ci[,1]
  data.frame(Scenario=sc$Scenario,Replicate=i,Case=s$case,B=s$B,Method=method,Parameter=LFR_PARAMETERS,True=as.numeric(truth),Estimate=as.numeric(est),Lower=ci[,1],Upper=ci[,2],Valid=valid,Covered=valid&ci[,1]<=truth&ci[,2]>=truth,Length=ifelse(valid,ci[,2]-ci[,1],NA_real_))
}
extra_one <- function(sc,i,cfg,do_prior,do_boot) {
  seed <- cfg$seed+as.integer(sub('S','',sc$Scenario))*100000L+i
  set.seed(seed); s <- simulate_sample(sc); truth <- quantities(LFR_TRUE,cfg$t0); out <- list(); critical <- list()
  if(do_prior) for(j in seq_along(priors)) {
    pr <- priors[[j]]; set.seed(seed+10000000L+j); d <- derived(posterior_draw(s,pr,if(cfg$mode=='pilot') 1000L else 4000L),cfg$t0)
    out[[length(out)+1L]] <- metric_rows(s,sc,i,paste0('Prior-',names(priors)[j]),exact_ref(s,pr,cfg$t0),t(apply(d,2,hpd)),truth)
  }
  if(do_boot) for(j in 1:2) {
    method <- c('MLE','MPS')[j]; f <- fit_classical(s,method); est <- if(f$ok) quantities(f$p,cfg$t0) else rep(NA_real_,4)
    out[[length(out)+1L]] <- metric_rows(s,sc,i,paste0(method,'-Chi2'),est,profile_intervals(f,s,method,cfg$t0),truth)
    set.seed(seed+20000000L+j); bc <- boot_cal(f,sc,method,cfg)
    ci <- if(all(is.finite(bc$critical))) profile_intervals(f,s,method,cfg$t0,critical=pmax(bc$critical,1e-10)) else empty_bounds()
    out[[length(out)+1L]] <- metric_rows(s,sc,i,paste0(method,'-Boot'),est,ci,truth)
    critical[[j]] <- data.frame(Scenario=sc$Scenario,Replicate=i,Method=method,Parameter=LFR_PARAMETERS,Critical=bc$critical,Successful=bc$success)
  }
  list(raw=bind(out),critical=bind(critical))
}
compact_summary <- function(x,keys) {
  bind(lapply(split(x,x[keys],drop=TRUE),function(z) {e <- z$Estimate-z$True; v <- tolower(as.character(z$Valid)) %in% c('true','t','1'); cbind(z[1,keys,drop=FALSE],data.frame(N=nrow(z),Success=sum(is.finite(e)),Valid=sum(v),Bias=safe_mean(e),RMSE=sqrt(safe_mean(e^2)),CP_all=sum(tolower(as.character(z$Covered)) %in% c('true','t','1'))/nrow(z),CP_valid=if(any(v))mean(tolower(as.character(z$Covered[v])) %in% c('true','t','1')) else NA_real_,AIL=safe_mean(z$Length))) }))
}
compact_tex <- function(x,path,caption) {
  # longtable supports multi-page supplementary tables; booktabs required.
  hdr <- gsub('_',' ',names(x),fixed=TRUE); lines <- c('\\begingroup\\scriptsize',paste0('\\begin{longtable}{',paste(rep('r',ncol(x)),collapse=''),'}'),paste0('\\caption{',caption,'}\\\\'), '\\toprule',tex_row(hdr),'\\midrule','\\endfirsthead','\\toprule',tex_row(hdr),'\\midrule','\\endhead')
  for(i in seq_len(nrow(x))) lines <- c(lines,tex_row(vapply(x,function(col)if(is.numeric(col))fmt(col[i],if(all(is.na(col)|col==round(col)))0 else 4) else gsub('_','-',as.character(col[i]),fixed=TRUE),'')))
  writeLines(c(lines,'\\bottomrule','\\end{longtable}','\\endgroup'),path)
}
run_extra <- function(design,cfg,path,do_prior,do_boot,N) {
  dir.create(path,recursive=TRUE,showWarnings=FALSE); all <- list()
  for(j in seq_len(nrow(design))) {
    sc <- design[j,,drop=FALSE]; ck <- file.path(path,paste0(sc$Scenario,'.rds')); sig <- list(sc=sc,cfg=cfg,truth=LFR_TRUE,priors=priors,N=N,do_prior=do_prior,do_boot=do_boot,version=1)
    parts <- list(); if(cfg$resume && file.exists(ck)) {old <- readRDS(ck); stopifnot(identical(old$sig,sig)); parts <- old$parts}
    cat(sc$Scenario, ' / ', N, ' replications\n'); if(length(parts)<N) for(i in seq.int(length(parts)+1L,N)) {parts[[i]] <- extra_one(sc,i,cfg,do_prior,do_boot); if(i%%10==0||i==N) atomic_save(list(sig=sig,parts=parts),ck)}
    all[[j]] <- parts
  }
  a <- unlist(all,recursive=FALSE); raw <- bind(lapply(a,`[[`,'raw')); write.csv(raw,file.path(path,'raw.csv'),row.names=FALSE); write.csv(bind(lapply(a,`[[`,'critical')),file.path(path,'Bootstrap_critical.csv'),row.names=FALSE)
  for(k in list(c('Scenario','Method','Parameter'),c('Scenario','Case','Method','Parameter'))) {z <- compact_summary(raw,k); tag <- if(length(k)==3)'Summary' else 'By_case'; write.csv(z,file.path(path,paste0(tag,'.csv')),row.names=FALSE); compact_tex(z,file.path(path,paste0(tag,'.tex')),paste('Additional simulation:',tag))}
}

# Independent entry points.
make_cfg <- function(pilot=FALSE,out=ROOT,resume=TRUE) {
  cfg <- LFR_CONFIG; cfg$mode <- if(pilot) 'pilot' else 'full'
  cfg$output_dir <- out; cfg$resume <- resume; cfg$run_diagnostics <- FALSE
  cfg$bayes_iter_pilot <- 1200L; cfg$bayes_burn_pilot <- 200L; cfg$is_pilot <- 1000L
  cfg$bootstrap_n <- if(pilot) 19L else 399L; cfg
}
with_truth <- function(group,fun) {
  old <- LFR_TRUE; on.exit(LFR_TRUE <<- old)
  LFR_TRUE <<- switch(group,P1=c(alpha=.6,beta=.4),P2=c(alpha=.8,beta=.05),P3=c(alpha=.05,beta=.8),stop('Unknown group'))
  fun()
}
additional_design <- read.table(text="Group,Scenario,T1,T2
P2,S01,3.5172693453990607,4.970586867106429
P2,S02,4.082799591354797,5.492129584262529
P2,S03,2.8060991370569393,3.947185684938606
P2,S04,2.9839688510646685,4.128627385632536
P2,S05,4.182686226717711,5.620906264811247
P2,S06,2.47985823407427,3.5925697875601985
P2,S31,4.253530796515355,5.662223772171926
P2,S36,2.962664966573985,4.156309340383995
P2,S37,4.513299575542838,6.0130803173725464
P2,S38,1.8923272698946663,3.1298639251903664
P2,S39,3.533860385307321,4.710366001041318
P2,S40,4.68992171323861,6.203950958224711
P3,S01,2.7464932415375265,3.2863007572995286
P3,S02,2.9874577444875534,3.5105916355396083
P3,S03,2.4085182559877767,2.8724828905170163
P3,S04,2.4646830977649983,2.9465814143124542
P3,S05,3.004550247007113,3.5360307752167572
P3,S06,2.2171157245878863,2.775547929206567
P3,S31,3.027686023696858,3.522900857079484
P3,S36,2.4954929135673463,2.967987369288612
P3,S37,3.1732433437219765,3.677589779216192
P3,S38,1.9626299820592885,2.5568852892504106
P3,S39,2.6970743132189625,3.2379445629075283
P3,S40,3.2073627741466706,3.761840054332966",sep=",",header=TRUE,stringsAsFactors=FALSE)
module_design <- function(cfg,group) {
  d <- create_design(cfg)
  if(group!='P1') {
    v <- additional_design[additional_design$Group==group,,drop=FALSE]
    stopifnot(nrow(v)==12L, !anyDuplicated(v$Scenario))
    d <- d[match(v$Scenario,d$Scenario),,drop=FALSE]
    d$T1 <- v$T1; d$T2 <- v$T2
  }
  stopifnot(all(is.finite(d$T1)),all(d$T1>0),all(d$T2>d$T1)); d
}
export_summary <- function(x,path,name,keys) {
  z <- compact_summary(x,keys); write.csv(z,file.path(path,paste0(name,'.csv')),row.names=FALSE)
  compact_tex(z,file.path(path,paste0(name,'.tex')),gsub('_',' ',name)); invisible(z)
}
export_study <- function(res) {
  x <- merge(res$raw$raw,res$raw$cases[,c('Scenario','Replicate','Case','B')],by=c('Scenario','Replicate'))
  x$Valid <- x$Interval_valid
  export_summary(x,res$path,'Case_summary',c('Scenario','Case','Method','Parameter'))
  export_summary(x,res$path,'Pooled_summary',c('Method','Parameter'))
  o <- merge(res$raw$objective,res$raw$cases[,c('Scenario','Replicate','Case')],by=c('Scenario','Replicate'))
  if(nrow(o)) { b <- bind(lapply(split(o,list(o$Scenario,o$Case,o$Method),drop=TRUE),function(z) data.frame(Scenario=z$Scenario[1],Case=z$Case[1],Method=z$Method[1],N=nrow(z),Boundary=sum(z$Boundary,na.rm=TRUE),Success=sum(z$Successful)))); write.csv(b,file.path(res$path,'Boundary_by_case.csv'),row.names=FALSE); compact_tex(b,file.path(res$path,'Boundary_by_case.tex'),'Boundary solutions by case') }
  invisible(res)
}
run_baseline <- function(pilot=FALSE,out=ROOT,resume=TRUE) with_truth('P1',function(){
  cfg <- make_cfg(pilot,out,resume); export_study(run_study(cfg,module_design(cfg,'P1'),prior_name='Baseline'))
})
run_additional <- function(pilot=FALSE,out=ROOT,resume=TRUE) invisible(lapply(c('P2','P3'),function(group) with_truth(group,function(){
  cfg <- make_cfg(pilot,out,resume); export_study(run_study(cfg,module_design(cfg,group),prior_name=group))
})))
run_prior_sensitivity <- function(pilot=FALSE,out=ROOT,resume=TRUE) invisible(lapply(c('P1','P2','P3'),function(group) with_truth(group,function(){
  cfg <- make_cfg(pilot,out,resume); d <- module_design(cfg,group); d <- d[d$Scenario %in% c('S04','S06','S31'),,drop=FALSE]
  path <- file.path(out,cfg$mode,'Priors',group); run_extra(d,cfg,path,TRUE,FALSE,if(pilot) 50L else 1000L)
  x <- read.csv(file.path(path,'raw.csv')); export_summary(x,path,'Pooled_prior',c('Method','Parameter'))
})))
S91_thresholds <- rbind(
  P1=c(T1=0.33817366584207076,T2=0.7331407756612118),
  P2=c(T1=0.27366536136363195,T2=0.6607997340523558),
  P3=c(T1=0.6952702908373044,T2=1.1140274636623404)
)
get_S91_thresholds <- function(group) S91_thresholds[group,]
run_bootstrap <- function(pilot=FALSE,out=ROOT,resume=TRUE) invisible(lapply(c('P1','P2','P3'),function(group) with_truth(group,function(){
  cfg <- make_cfg(pilot,out,resume); d <- module_design(cfg,group); d <- d[d$Scenario %in% c('S06','S40'),,drop=FALSE]
  v <- S91_thresholds[group,]
  stopifnot(all(is.finite(v)),v[1]>0,v[2]>v[1])
    small <- d[1,,drop=FALSE]; small$Scenario <- 'S91'; small$n <- 30L; small$m <- 20L; small$fraction <- 2/3; small$Scheme <- 'R1'; small$p <- NA_real_
    small$q1 <- NA_real_; small$q2 <- NA_real_; small$T1 <- v[1]; small$T2 <- v[2]
    d <- rbind(d,small)
  path <- file.path(out,cfg$mode,'Bootstrap',group); dir.create(path,recursive=TRUE,showWarnings=FALSE)
  write.csv(d,file.path(path,'Design.csv'),row.names=FALSE)

  run_extra(d,cfg,path,FALSE,TRUE, if(pilot) 50L else 300L)
  x <- read.csv(file.path(path,'raw.csv')); z <- subset(x,Scenario=='S91' & Case=='III' & B>=10 & B<=13); if(nrow(z)) export_summary(z,path,'S91_conditional',c('Method','Parameter')) else message('No qualifying S91 samples')
})))
run_diagnostics <- function(pilot=FALSE,out=ROOT) with_truth('P1',function(){
  cfg <- make_cfg(pilot,out); d <- module_design(cfg,'P1'); path <- file.path(out,cfg$mode,'Diagnostics'); dir.create(path,recursive=TRUE,showWarnings=FALSE)
  z <- bind(lapply(which(d$Scenario %in% c('S04','S40')),function(j) check_chains(d[j,,drop=FALSE],cfg,LFR_PRIOR,path))); write.csv(z,file.path(path,'Diagnostics.csv'),row.names=FALSE); compact_tex(z,path=file.path(path,'Diagnostics.tex'),caption='Multichain diagnostics'); invisible(z)
})
run_all <- function(pilot=FALSE,out=ROOT,resume=TRUE) {
  self_test(); run_baseline(pilot,out,resume); run_additional(pilot,out,resume)
  run_bootstrap(pilot,out,resume); run_prior_sensitivity(pilot,out,resume); run_diagnostics(pilot,out)
  message('All modules executed; inspect output validity and S91 qualifying counts.')
  invisible(TRUE)
}
check_S91 <- function(N = 50L) {
  
  invisible(lapply(c("P1", "P2", "P3"),
                   function(group) with_truth(group, function() {
                     
                     cfg <- make_cfg(pilot = TRUE)
                     
                     v <- get_S91_thresholds(group)

                     sc <- list(
                       Scenario = "S91",
                       n = 30L,
                       m = 20L,
                       Scheme = "R1",
                       T1 = unname(v[1]),
                       T2 = unname(v[2])
                     )
                     
                     set.seed(cfg$seed + 910001L)
                     
                     samples <- replicate(
                       N, simulate_sample(sc),
                       simplify = FALSE
                     )
                     
                     B <- sapply(samples, function(s) s$B)
                     Case <- sapply(samples, function(s) s$case)
                     
                     qualified <- Case == "III" &
                       B >= 10 & B <= 13
                     
                     cat("\nConfiguration:", group, "\n")
                     cat("T1:", sc$T1, "\n")
                     cat("T2:", sc$T2, "\n")
                     cat("Mean B:", mean(B), "\n")
                     cat("Qualifying samples:",
                         sum(qualified), "/", N, "\n")
                     cat("Percentage:",
                         100 * mean(qualified), "%\n")
                     
                     print(table(B))
                     print(table(Case))
                     
                   })
  ))
}
run_pilot <- function(out=ROOT,resume=TRUE) run_all(TRUE,out,resume)
# Load with source(file.choose()). No automatic simulation.
# run_pilot()
 run_baseline()
 run_additional()
 run_bootstrap()
 run_prior_sensitivity()
run_diagnostics()
 run_all()
# run_bootstrap(pilot=TRUE)
