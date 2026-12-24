# Real-data analysis; base R >= 4.1. Fixed artificial samples are archived inputs.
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
profile_intervals <- function(f,s,method,t0,level=.95) {
  ans <- empty_bounds(); if(!f$ok||s$B==0) return(ans)
  y <- s$y; D <- c(s$D1,s$D2/2); X <- if(method=='MLE') cbind(1,y) else mps_parts(s)$X
  if(method=='MPS') D <- mps_parts(s)$v
  value <- function(p) {u <- drop(X%*%p); if(any(u<=0))return(-Inf); sum(if(method=='MLE') log(u) else log(-expm1(-u)))-sum(D*p)}
  deriv <- function(p,d) {u <- drop(X%*%p); if(any(u<=0))return(Inf); v <- drop(X%*%d); sum(if(method=='MLE') v/u else v*exp(-u)/(-expm1(-u)))-sum(D*d)}
  profile <- function(z,cvec) {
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
  cutoff <- value(f$p)-qchisq(level,df=1)/2
  C <- rbind(c(1,0),c(0,1),c(t0,t0^2/2),c(1,t0))
  for(j in 1:4) {
    cvec <- C[j,]; center <- sum(cvec*f$p)
    if(profile(0,cvec)>=cutoff) lower <- 0 else {
      lo <- 0; hi <- center; for(i in 1:32) {mid <- (lo+hi)/2; if(profile(mid,cvec)<cutoff)lo <- mid else hi <- mid}; lower <- (lo+hi)/2
    }
    lo <- center; hi <- max(2*center,.1); while(profile(hi,cvec)>=cutoff) hi <- 2*hi
    for(i in 1:32) {mid <- (lo+hi)/2; if(profile(mid,cvec)>=cutoff)lo <- mid else hi <- mid}; upper <- (lo+hi)/2
    ans[j,] <- if(j==3) exp(-c(upper,lower)) else c(lower,upper)
  }; ans
}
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
ess <- function(x) {
  n <- length(x); if(n<40||var(x)<=0) return(NA_real_)
  a <- as.numeric(acf(x,lag.max=n-1L,plot=FALSE)$acf)[-1]; k <- length(a)%/%2L
  v <- a[2*seq_len(k)-1]+a[2*seq_len(k)]; z <- which(v<=0)
  if(length(z)) v <- head(v,z[1]-1L)
  min(n,n/max(1,1+2*sum(cummin(v))))
}
DATA <- list(
  D58=c(0.014,0.034,0.059,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.839,0.917,0.969,0.991,1.064,1.088,1.091,1.174,1.27,1.275,1.355,1.397,1.477,1.578,1.649,1.702,1.893,1.932,2.001,2.161,2.292,2.326,2.337,2.628,2.785,2.811,2.886,2.993,3.122,3.248,3.715,3.79,3.857,3.912,4.1,4.106,4.116,4.315,4.51,4.58,5.267,5.299,5.583,6.065,9.701),
  D35=c(0.374,2.405,2.169,2.301,2.506,5.119,1.26,0.495,1.933,1.373,1.092,0.09,1.295,0.008,0.564,0.959,4.446,0.084,0.921,1.76,1.022,3.087,1.926,3.926,1.395,0.134,1.892,2.135,1.414,0.688,2.32,8.596,1.858,1.921,0.686,0.058,0.061,1.284,2.971,2.808,3.669,3.492,0.681,0.48,0.017,0.245,0.353,0.535,2.598,0.238),
  D30=c(1.43,0.11,0.71,0.77,2.63,1.49,3.46,2.46,0.59,0.74,1.23,0.94,4.36,0.4,1.74,4.73,2.23,0.45,0.7,1.06,1.46,0.3,1.82,2.37,0.63,1.23,1.24,1.97,1.86,1.17)
)

FIXED <- list(
list(Dataset="D58",Scheme="R1",n=60,m=40,T1=1.5,T2=4.5,Tstar=4.106,Rstar=8,Case="II",Seed=20266928L,y=c(0.014,0.034,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.839,0.917,0.969,1.088,1.091,1.174,1.27,1.355,1.397,1.477,1.702,2.001,2.161,2.292,2.326,2.628,2.785,2.811,2.886,2.993,3.248,3.715,3.79,3.912,4.1,4.106),r=c(1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0),R=c(1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0)),
list(Dataset="D58",Scheme="R2",n=60,m=40,T1=1.5,T2=4.5,Tstar=4.5,Rstar=4,Case="III",Seed=20266929L,y=c(0.014,0.034,0.061,0.069,0.08,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.991,1.064,1.088,1.174,1.27,1.355,1.397,1.578,1.649,1.893,2.161,2.292,2.628,2.785,2.811,2.886,2.993,3.122,3.715,3.79,3.857,3.912,4.1),r=c(2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0),R=c(2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)),
list(Dataset="D58",Scheme="R3",n=60,m=40,T1=1.5,T2=4.5,Tstar=2.785,Rstar=15,Case="II",Seed=20266930L,y=c(0.014,0.034,0.059,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.381,0.464,0.479,0.556,0.574,0.839,0.917,0.969,0.991,1.064,1.088,1.091,1.174,1.27,1.275,1.355,1.397,1.477,1.578,1.649,1.702,1.893,1.932,2.001,2.161,2.292,2.326,2.337,2.628,2.785),r=c(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1),R=c(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,0)),
list(Dataset="D58",Scheme="R4",n=60,m=40,T1=1.5,T2=4.5,Tstar=4.5,Rstar=6,Case="III",Seed=20266931L,y=c(0.014,0.034,0.059,0.061,0.069,0.08,0.123,0.142,0.165,0.21,0.464,0.479,0.556,0.839,0.917,0.969,0.991,1.064,1.088,1.091,1.174,1.27,1.355,1.397,1.477,1.649,1.702,2.001,2.292,2.811,2.886,3.122,3.715,3.79,3.857,3.912,4.116,4.315),r=c(1,1,1,1,1,1,1,1,1,0,0,0,1,1,0,1,1,0,1,0,0,1,0,1,0),R=c(1,1,1,1,1,1,1,1,1,0,0,0,1,1,0,1,1,0,1,0,0,1,0,1,0,0,0,0,1,2,0,0,0,0,0,0,0,0,0,1)),
list(Dataset="D58",Scheme="R5",n=60,m=40,T1=1.5,T2=4.5,Tstar=4.5,Rstar=4,Case="III",Seed=20266932L,y=c(0.014,0.034,0.059,0.061,0.069,0.123,0.142,0.165,0.21,0.381,0.464,0.556,0.574,0.839,0.969,1.064,1.088,1.091,1.174,1.397,1.477,1.702,1.932,2.001,2.161,2.292,2.326,2.337,2.811,3.122,3.248,3.715,3.912,4.1,4.106,4.315),r=c(3,5,4,1,3,0,1,0,0,2,0,0,1,0,0,0,0,0,0,0,0),R=c(3,5,4,1,3,0,1,0,0,2,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)),
list(Dataset="D35",Scheme="R1",n=50,m=35,T1=1.0,T2=3.5,Tstar=2.598,Rstar=7,Case="II",Seed=20264628L,y=c(0.008,0.017,0.058,0.061,0.084,0.09,0.134,0.238,0.245,0.353,0.374,0.48,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.26,1.284,1.395,1.414,1.76,1.858,1.892,1.926,1.933,2.135,2.169,2.32,2.405,2.506,2.598),r=c(0,1,0,1,0,1,0,1,0,0,1,0,1,0,1,0,0,1),R=c(0,1,0,1,0,1,0,1,0,0,1,0,1,0,1,0,0,1,0,1,0,1,0,1,0,0,1,0,1,0,1,0,1,0,0)),
list(Dataset="D35",Scheme="R2",n=50,m=35,T1=1.0,T2=3.5,Tstar=3.5,Rstar=4,Case="III",Seed=20264629L,y=c(0.008,0.017,0.058,0.061,0.084,0.09,0.134,0.238,0.245,0.353,0.374,0.495,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.295,1.373,1.414,1.858,1.892,2.135,2.169,2.32,2.506,3.087,3.492),r=c(2,2,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0),R=c(2,2,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)),
list(Dataset="D35",Scheme="R3",n=50,m=35,T1=1.0,T2=3.5,Tstar=2.135,Rstar=15,Case="II",Seed=20264630L,y=c(0.008,0.017,0.058,0.061,0.084,0.09,0.134,0.238,0.245,0.353,0.374,0.48,0.495,0.535,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.26,1.284,1.295,1.373,1.395,1.414,1.76,1.858,1.892,1.921,1.926,1.933,2.135),r=c(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0),R=c(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,2,2,0)),
list(Dataset="D35",Scheme="R4",n=50,m=35,T1=1.0,T2=3.5,Tstar=2.598,Rstar=6,Case="II",Seed=20264631L,y=c(0.008,0.017,0.058,0.061,0.084,0.134,0.238,0.245,0.353,0.374,0.48,0.495,0.535,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.092,1.295,1.395,1.414,1.76,1.892,1.921,1.926,1.933,2.169,2.301,2.32,2.405,2.506,2.598),r=c(1,1,1,1,0,0,0,1,0,0,0,2,0,0,2,0,0,0,0),R=c(1,1,1,1,0,0,0,1,0,0,0,2,0,0,2,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,4)),
list(Dataset="D35",Scheme="R5",n=50,m=35,T1=1.0,T2=3.5,Tstar=3.5,Rstar=5,Case="III",Seed=20264632L,y=c(0.008,0.017,0.058,0.061,0.09,0.134,0.238,0.245,0.353,0.48,0.495,0.535,0.564,0.681,0.686,0.688,0.921,0.959,1.022,1.26,1.284,1.295,1.858,1.892,2.135,2.169,2.506,2.598,2.808,3.087),r=c(3,4,1,1,2,1,2,0,1,0,0,0,0,0,0,0,0,0),R=c(3,4,1,1,2,1,2,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)),
list(Dataset="D30",Scheme="R1",n=30,m=20,T1=0.75,T2=1.2,Tstar=1.2,Rstar=14,Case="III",Seed=20264128L,y=c(0.11,0.3,0.4,0.45,0.59,0.7,0.71,0.74,0.77,0.94,1.06,1.17),r=c(1,0,1,0,1,0,1,0),R=c(1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0)),
list(Dataset="D30",Scheme="R2",n=30,m=20,T1=0.75,T2=1.2,Tstar=1.2,Rstar=10,Case="III",Seed=20264129L,y=c(0.11,0.3,0.4,0.45,0.59,0.63,0.7,0.71,0.74,1.17),r=c(2,2,1,1,1,1,1,1,0),R=c(2,2,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0)),
list(Dataset="D30",Scheme="R3",n=30,m=20,T1=0.75,T2=1.2,Tstar=1.2,Rstar=17,Case="III",Seed=20264130L,y=c(0.11,0.3,0.4,0.45,0.59,0.63,0.7,0.71,0.74,0.77,0.94,1.06,1.17),r=c(0,0,0,0,0,0,0,0,0),R=c(0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,2,2,0)),
list(Dataset="D30",Scheme="R4",n=30,m=20,T1=0.75,T2=1.2,Tstar=1.2,Rstar=17,Case="III",Seed=20264131L,y=c(0.11,0.3,0.4,0.45,0.59,0.63,0.71,0.74,0.77,0.94,1.06,1.17),r=c(1,0,0,0,0,0,0,0),R=c(1,0,0,0,0,0,0,0,1,1,0,0,1,0,0,0,0,0,0,6)),
list(Dataset="D30",Scheme="R5",n=30,m=20,T1=0.75,T2=1.2,Tstar=1.2,Rstar=14,Case="III",Seed=20264132L,y=c(0.11,0.3,0.4,0.45,0.59,0.63,0.74,0.77,0.94,1.17),r=c(1,0,0,3,0,1,1),R=c(1,0,0,3,0,1,1,0,0,0,0,1,1,0,0,1,0,1,0,0)),
list(Dataset="D30",Scheme="R2-add",n=30,m=20,T1=2.0,T2=2.5,Tstar=2.37,Rstar=0,Case="II",Seed=20264129L,y=c(0.11,0.3,0.4,0.45,0.59,0.63,0.7,0.71,0.74,1.17,1.23,1.24,1.43,1.46,1.49,1.74,1.82,1.86,2.23,2.37),r=c(2,2,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0),R=c(2,2,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0)),
list(Dataset="D30",Scheme="R4-add",n=30,m=20,T1=2.0,T2=2.5,Tstar=1.97,Rstar=6,Case="I",Seed=20264131L,y=c(0.11,0.3,0.4,0.45,0.59,0.63,0.71,0.74,0.77,0.94,1.06,1.17,1.23,1.24,1.43,1.49,1.74,1.82,1.86,1.97),r=c(1,0,0,0,0,0,0,0,1,1,0,0,1,0,0,0,0,0,0),R=c(1,0,0,0,0,0,0,0,1,1,0,0,1,0,0,0,0,0,0,6))
)
sp <- function(z) pmax(z,0)+log1p(exp(-abs(z)))
lex <- function(z) z+log(-expm1(-z)) # log(expm1(z)), z>=0
l1m <- function(z) log(-expm1(-z)) # log(1-exp(-z))
la <- function(a,b) {m<-pmax(a,b);m+log1p(exp(-abs(a-b)))}
Hcdf <- function(H) -expm1(-H)
# Registry constructor. d and p accept original x, internal parameters on log scale.
# Original parameters produced by transform; a scale changes numerical conditioning,
# never the family. Fixed-unit families Chen, Lindley, Burr X, etc use x unscaled.
registry <- function(x, bounds=list()) {
 s<-mean(x); z<-list()
 if(!is.null(bounds$BetaCommon)&&!is.null(bounds$BetaShifted)&&isTRUE(all.equal(bounds$BetaCommon,bounds$BetaShifted)))stop('Identical Beta supports define the same model; do not duplicate it')
 add <- function(id,pars,ld,cd,starts=NULL,transform=function(p)p, lower=NULL,upper=NULL, q=NULL) {
   k<-length(pars); if(is.null(starts)) starts<-rbind(rep(0,k),rep(-1,k),rep(1,k),rep(-3,k))
   starts<-as.matrix(starts); stopifnot(ncol(starts)==k)
   if(is.null(lower))lower<-rep(-22,k);if(is.null(upper))upper<-rep(22,k)
   z[[id]]<<-list(id=id,k=k,ld=ld,cd=cd,starts=starts,lower=lower,upper=upper,q=q,
                 transform=function(t)setNames(as.numeric(transform(t)),pars))
 }
 # For hazard-based families, log density = log hazard - cumulative hazard.
 hz <- function(id,pars,H,lh,starts=NULL,transform=function(p)p,lower=NULL,upper=NULL,q=NULL) {
   add(id,pars,function(x,p)lh(x,p)-H(x,p),function(x,p)Hcdf(H(x,p)),starts,transform,lower,upper,q)
 }
 scale2<-function(p)c(exp(p[1])*s,exp(p[2]))
 rate2<-function(p)c(exp(p[1])/s,exp(p[2])/s)
 add('W',c('scale','shape'),function(x,p)dweibull(x,exp(p[2]),s*exp(p[1]),log=TRUE),function(x,p)pweibull(x,exp(p[2]),s*exp(p[1])),transform=scale2,q=function(u,p)qweibull(u,exp(p[2]),s*exp(p[1])))
 add('Exp','rate',function(x,p)dexp(x,exp(p[1])/s,log=TRUE),function(x,p)pexp(x,exp(p[1])/s),transform=function(p)exp(p)/s,q=function(u,p)qexp(u,exp(p[1])/s))
 add('LN',c('meanlog','sdlog'),function(x,p)dlnorm(x,log(s)+p[1],exp(p[2]),log=TRUE),function(x,p)plnorm(x,log(s)+p[1],exp(p[2])),transform=function(p)c(log(s)+p[1],exp(p[2])),q=function(u,p)qlnorm(u,log(s)+p[1],exp(p[2])))
 add('Gam',c('shape','rate'),function(x,p)dgamma(x,exp(p[1]),rate=exp(p[2])/s,log=TRUE),function(x,p)pgamma(x,exp(p[1]),rate=exp(p[2])/s),starts=rbind(c(0,0),c(2,2),c(4,4)),transform=function(p)c(exp(p[1]),exp(p[2])/s),q=function(u,p)qgamma(u,exp(p[1]),rate=exp(p[2])/s))
 add('LogLogistic',c('scale','shape'),function(x,p){v<-exp(p[2])*(log(x/s)-p[1]);p[2]-log(x)+v-2*sp(v)},function(x,p)plogis(exp(p[2])*(log(x/s)-p[1])),transform=scale2,q=function(u,p)s*exp(p[1]+qlogis(u)/exp(p[2])))
 hz('Rayleigh','sigma',function(x,p).5*(x/(s*exp(p[1])))^2,function(x,p)log(x)-2*(log(s)+p[1]),transform=function(p)s*exp(p),q=function(u,p)s*exp(p[1])*sqrt(-2*log1p(-u)))
 hz('Gom',c('lambda','alpha'),function(x,p)exp(p[1]+lex(exp(p[2])*x/s)-p[2]),function(x,p)p[1]-log(s)+exp(p[2])*x/s,starts=rbind(c(-2,0),c(-4,1),c(0,-4)),transform=rate2,q=function(u,p)s*log1p(-log1p(-u)*exp(p[2]-p[1]))/exp(p[2]))
 add('EpW',c('k','scale'),function(x,p){k<-exp(p[1]);v<-log(x/s)-p[2];t<-exp(k*v);log(1.5)+p[1]-log(s)-p[2]+(k-1)*v-2*t+log(2-exp(-t))},function(x,p){t<-exp(exp(p[1])*(log(x/s)-p[2]));Hcdf(2*t-log(1.5-.5*exp(-t)))},starts=rbind(c(0,0),c(-1,-1),c(1,1),c(-3,-3),c(1,0),c(0,1)),lower=c(-8,-22),upper=c(8,22),transform=function(p)c(exp(p[1]),s*exp(p[2])))
 hz('T2HTW',c('delta','shape','rate'),function(x,p){d<-exp(p[1]);t<-exp(p[3]+exp(p[2])*log(x/s));den<-la(p[1]+l1m(t),-t);d*(2*t+den)},function(x,p){t<-exp(p[3]+exp(p[2])*log(x/s));den<-la(p[1]+l1m(t),-t);p[1]+p[2]+p[3]-log(s)+(exp(p[2])-1)*log(x/s)+la(log(2)+p[1]+l1m(t),sp(p[1])-t)-den},starts=do.call(rbind,lapply(c(-6,-2,0,2,6),function(d)rbind(c(d,0,0),c(d,1,-2),c(d,-1,1)))),lower=c(-16,-8,-24),upper=c(12,8,24),transform=function(p)c(exp(p[1:2]),exp(p[3]-exp(p[2])*log(s))))
 z
}
profile_gom <- function(x) {
 s<-mean(x);y<-x/s;n<-length(x)
 logW<-function(b){v<-if(b==0)log(y) else lex(b*y)-log(b);m<-max(v);m+log(sum(exp(v-m)))}
 lp<-function(b)n*(log(n)-logW(b)-log(s)-1)+b*sum(y)
 score0<-sum(y)-n*sum(y^2)/(2*sum(y));hi<-1
 if(score0<=0)b<-0 else {while(lp(2*hi)>lp(hi)){hi<-2*hi;if(hi>1e5)stop('Gompertz profile unbracketed')};b<-optimize(lp,c(0,2*hi),maximum=TRUE,tol=1e-11)$maximum}
 a<-exp(log(n)-logW(b));list(lambda=a/s,alpha=b/s,t=c(log(a),log(b)),ll=lp(b),boundary=b==0,profile=lp)
}
# Robust one-dimensional profiles: eliminate the scale/rate analytically.
profile_weibull <- function(x) {
  s<-mean(x); y<-log(x/s); n<-length(x)
  stopifnot(all(is.finite(y)),diff(range(y))>0)
  score<-function(k){v<-k*(y-max(y));w<-exp(v);1/k+mean(y)-sum(w*y)/sum(w)}
  hi<-1;while(score(hi)>0){hi<-2*hi;if(hi>1e8)stop('Weibull shape not bracketed')}
  k<-uniroot(score,c(1e-10,hi),tol=1e-11)$root
  v<-k*(y-max(y)); ls<-max(y)+log(mean(exp(v)))/k
  c(ls,log(k))
}
fit_one <- function(x,id,bounds=list(),fast=FALSE,warm=NULL) {
 if(id=='LFR') return(fit_lfr_complete(x))
 m<-registry(x,bounds)[[id]];if(is.null(m))stop('Not applicable: external Beta bounds not supplied')
 nll<-function(t){v<-suppressWarnings(m$ld(x,t));if(length(v)!=length(x)||any(!is.finite(v)))return(1e100);-sum(v)}
 if(id=='Gom') {
  g<-profile_gom(x);t<-g$t;ll<-g$ll;boundary<-g$boundary
  if(boundary){m$ld<-function(x,p)dexp(x,g$lambda,log=TRUE);m$cd<-function(x,p)pexp(x,g$lambda);m$q<-function(u,p)qexp(u,g$lambda);m$transform<-function(p)c(lambda=g$lambda,alpha=0)}
 } else if(id=='W') {
  t<-profile_weibull(x)
  ll<--nll(t);boundary<-FALSE
  if(!is.finite(ll)||ll< -1e90)stop('Profile fit has invalid likelihood')
  if(id=='W' && ll < sum(dexp(x,1/mean(x),log=TRUE))-1e-7)stop('Weibull failed exponential nesting check')
 } else {
  st<-m$starts;if(id=='T2HTW'){w<-profile_weibull(x);st<-rbind(c(0,w[2],-log(2)-exp(w[2])*w[1]),st)};if(!is.null(warm)&&all(is.finite(warm)))st<-rbind(warm,st)
  fits<-lapply(seq_len(nrow(st)),function(j)tryCatch(suppressWarnings(optim(pmin(m$upper-1e-7,pmax(m$lower+1e-7,st[j,])),nll,method='L-BFGS-B',lower=m$lower,upper=m$upper,control=list(maxit=1500,factr=1e3,pgtol=1e-8))),error=function(e)NULL))
  fits<-Filter(function(a)!is.null(a)&&is.finite(a$value)&&a$value<1e90&&a$convergence==0L,fits)
  if(!length(fits))stop('No converged finite optimum')
  f<-fits[[which.min(vapply(fits,`[[`,numeric(1),'value'))]];t<-f$par;ll<--f$value;boundary<-any(t-m$lower<1e-4|m$upper-t<1e-4)
 }
 if(id=='T2HTW'){w<-profile_weibull(x);stopifnot(ll>=sum(dweibull(x,exp(w[2]),mean(x)*exp(w[1]),log=TRUE))-1e-5)}
 par<-m$transform(t);se<-rep(NA_real_,length(par));status<-if(boundary)'boundary; inspect' else 'OK'
 if(!fast&&!boundary){h<-tryCatch(suppressWarnings(optimHess(t,nll)),error=function(e)NULL)
  if(!is.null(h)&&all(is.finite(h))&&min(eigen(h,symmetric=TRUE,only.values=TRUE)$values)>1e-8){v<-solve(h);J<-sapply(seq_along(t),function(i){d<-rep(0,length(t));d[i]<-1e-5;(m$transform(t+d)-m$transform(t-d))/(2e-5)});J<-matrix(J,nrow=length(par));se<-sqrt(pmax(0,diag(J%*%v%*%t(J))))}else status<-'Hessian uncertain; inspect'
 }
 names(se)<-names(par);F<-function(v)m$cd(v,t);D<-function(v)exp(m$ld(v,t));Q<-function(u){if(!is.null(m$q))return(m$q(u,t));vapply(u,function(p){hi<-max(x);for(j in 1:80){if(isTRUE(F(hi)>=p))break;hi<-2*hi};if(!isTRUE(F(hi)>=p))stop('Quantile not bracketed');uniroot(function(y)F(y)-p,c(1e-100,hi),tol=1e-10*mean(x),extendInt='no')$root},numeric(1))}
 # Probability coherence check at observed points and finite-difference density check.
 u<-F(sort(x));if(any(!is.finite(u))||any(u< -1e-9|u>1+1e-9)||any(diff(u)< -1e-9))stop('Invalid fitted CDF')
 if(!fast){v<-as.numeric(quantile(x,c(.15,.35,.65,.85)));eps<-v*1e-5;num<-(F(v+eps)-F(v-eps))/(2*eps);den<-D(v);if(any(!is.finite(den))||any(abs(num-den)>2e-4*pmax(den,1/mean(x))))stop('PDF/CDF derivative check failed')}
 list(id=id,par=par,se=se,ll=ll,k=m$k,t=t,F=F,D=D,Q=Q,status=status,boundary=boundary)
}
stats_gof<-function(x,F){n<-length(x);i<-seq_len(n);u<-F(sort(x));stopifnot(all(is.finite(u)));u<-pmin(1,pmax(0,u));v<-pmin(1-1e-15,pmax(1e-15,u));c(KS=max(i/n-u,u-(i-1)/n),AD=-n-sum((2*i-1)*(log(v)+log1p(-rev(v))))/n,CvM=1/(12*n)+sum((u-(2*i-1)/(2*n))^2))}
# Refit every bootstrap sample. Failed replicates not silently discarded.
# If any failure occurs, report interval of possible p-values, not a fabricated p.
bootstrap<-function(x,f,B,bounds,seed){obs<-stats_gof(x,f$F);if(B==0)return(list(p=rep(NA_real_,3),lo=rep(NA_real_,3),hi=rep(NA_real_,3),fail=0L));set.seed(seed);hit<-rep(0,3);fail<-0L
 for(i in seq_len(B)){v<-tryCatch({y<-f$Q(runif(length(x)));g<-fit_one(y,f$id,bounds,fast=TRUE,warm=f$t);stats_gof(y,g$F)},error=function(e)NULL);if(is.null(v)||any(!is.finite(v)))fail<-fail+1L else hit<-hit+(v>=obs)}
 lo<-(1+hit)/(B+1);hi<-(1+hit+fail)/(B+1);list(p=if(fail==0L)lo else rep(NA_real_,3),lo=lo,hi=hi,fail=fail)}
fmt<-function(v)paste(formatC(v,digits=6,format='g'),collapse=', ')
row_fit<-function(x,f,b){n<-length(x);k<-f$k;a<-2*k-2*f$ll;g<-stats_gof(x,f$F);p0<-tryCatch(suppressWarnings(ks.test(x,f$F,exact=FALSE)$p.value),error=function(e)NA_real_)
 data.frame(Model=f$id,n=n,k=k,Parameter_names=paste(names(f$par),collapse=", "),Estimates=fmt(f$par),SE=fmt(f$se),LogLik=f$ll,AIC=a,AICC=a+2*k*(k+1)/(n-k-1),BIC=k*log(n)-2*f$ll,HQIC=2*k*log(log(n))-2*f$ll,CAIC=k*(log(n)+1)-2*f$ll,AD=unname(g[2]),AD_p=b$p[2],CvM=unname(g[3]),CvM_p=b$p[3],KS=unname(g[1]),KS_p=b$p[1],KS_naive=p0,KS_p_low=b$lo[1],KS_p_high=b$hi[1],Boot_fail=b$fail,Status=f$status,check.names=FALSE)}

# --------- Real-data workflow; all model choices fixed before estimation ---------
MODELS <- c('LFR','Exp','Rayleigh','W','Gam','Gom','LN','LogLogistic')
PAPER_MODELS <- MODELS
MODEL_LABEL <- c(LFR='LFR',Exp='EXP',Rayleigh='RAY',W='WEI',Gom='GOM',LN='LN',LogLogistic='LLOG',Gam='GAM',EpW='EPW',T2HTW='TII-HTW')
DATA_LABEL <- c(D58='Electrical appliances',D35='Components',D30='Repairable equipment',BloodCancer='Blood cancer',Turbochargers='Turbochargers',GlassFibres='Glass fibres (strength)',Boeing='Boeing 7913 inter-failure times',FoxRiver='Fox River stage differences',Rainfall='Rainfall')
REAL_SETTINGS <- list(out='LFR_real_data_R',data_names=c("D58","D35","D30"),paper_data=c('D58','D35','D30'),table_models=PAPER_MODELS,plot_models=PAPER_MODELS,B=3000L,bootstrap_models=MODELS,N=14000L,burn=2000L,thin=1L,IS=12000L,t0=.5,seed=20261127L,use_fixed=TRUE,run_censor=TRUE,plot_types=character(),plot_cols=4L)

sample_record <- function(y,r,ts,rs,case){
  stopifnot(all(is.finite(y)),all(y>0),all(diff(y)>0),length(r)<=length(y),all(r>=0),rs>=0,ts>0,all(y<=ts))
  a<-seq_along(r);list(y=y,r=r,A=length(r),B=length(y),Tstar=ts,Rstar=rs,case=case,D1=sum(y)+sum(r*y[a])+rs*ts,D2=sum(y^2)+sum(r*y[a]^2)+rs*ts^2)
}
fit_lfr_complete <- function(x){
  x<-sort(x);n<-length(x)
  # Complete data can contain ties: use likelihood only, not sample_record's MPS check.
  s<-list(y=x,r=numeric(),A=0L,B=n,Tstar=max(x),Rstar=0L,D1=sum(x),D2=sum(x^2))
  f<-fit_classical(s,'MLE');stopifnot(f$ok)
  p<-setNames(f$p,c('alpha','beta'));v<-if(all(is.finite(f$V))) sqrt(diag(f$V)) else rep(NA_real_,2)
  list(id='LFR',par=p,se=setNames(v,names(p)),ll=f$objective,k=2L,t=NULL,F=function(x)-expm1(-H(x,p)),D=function(x)(p[1]+p[2]*x)*S(x,p),Q=function(u)qLFR(u,p),status=if(f$boundary)'boundary; inspect' else 'OK',boundary=f$boundary)
}
# New samples only if requested. For a reproducible language comparison use FIXED.
# Reject observed ties, never jitter them or silently omit a failure.
construct_sample <- function(x,sc,seed){
 set.seed(seed);n<-length(x);m<-sc$m;R<-removal_plan(n,m,sc$Scheme);active<-seq_len(n);y<-numeric();r<-integer()
 for(i in seq_len(m)){
  id<-active[which.min(x[active])];v<-x[id];if(v>sc$T2)break
  y<-c(y,v);active<-active[active!=id];if(i==m)break
  if(v<=sc$T1){ri<-R[i];r<-c(r,ri);if(ri>0)active<-active[-sample.int(length(active),ri)]}
 }
 B<-length(y);ts<-if(B==m)tail(y,1)else sc$T2;ca<-if(B<m)'III'else if(ts<=sc$T1)'I'else 'II'
 stopifnot(B+sum(r)+length(active)==n);list(y=y,r=r,R=R,Tstar=ts,Rstar=length(active),Case=ca)
}
fmt4<-function(x) ifelse(is.finite(x),formatC(x,format='f',digits=4),'--')
texrow<-function(x)paste0(paste(x,collapse=' & '),' \\\\')
write_tex<-function(header,rows,path,caption,label,alignment=NULL){
 if(is.null(alignment))alignment<-paste0('l',paste(rep('r',length(header)-1),collapse=''))
 writeLines(c('\\begin{table}[htbp]','\\centering','\\footnotesize','\\setlength{\\tabcolsep}{3pt}',paste0('\\caption{',caption,'}'),paste0('\\label{',label,'}'),'\\begin{adjustbox}{max width=\\linewidth}',paste0('\\begin{tabular}{@{}',alignment,'@{}}'),'\\toprule',texrow(header),'\\midrule',rows,'\\bottomrule','\\end{tabular}','\\end{adjustbox}','\\end{table}'),path)
}
# Complete data goodness-of-fit audit. Tables may display a fixed subset; nothing removed from CSV.
fit_all <- function(cfg){
  stopifnot(all(cfg$data_names%in%names(DATA)),all(cfg$table_models%in%MODELS),all(cfg$plot_models%in%MODELS),all(cfg$bootstrap_models%in%MODELS),cfg$B>=0,cfg$B==as.integer(cfg$B))
  dir.create(cfg$out,recursive=TRUE,showWarnings=FALSE);rows<-list();failed<-list();fs<-list()
  for(nm in cfg$data_names){x<-DATA[[nm]];fs[[nm]]<-list()
    for(id in MODELS){message('Complete: ',nm,' / ',id)
      v<-tryCatch({f<-fit_one(x,id);b<-bootstrap(x,f,if(id%in%cfg$bootstrap_models)cfg$B else 0L,list(),cfg$seed+1000L*match(nm,names(DATA))+match(id,MODELS));list(f=f,d=row_fit(x,f,b))},error=function(e)e)
      if(inherits(v,'error')){failed[[length(failed)+1L]]<-data.frame(Dataset=nm,Model=id,Reason=conditionMessage(v));next}
      fs[[nm]][[id]]<-v$f;d<-v$d;d$Dataset<-nm;rows[[length(rows)+1L]]<-d
    }
  }
  a<-do.call(rbind,rows);stopifnot(!is.null(a));a$Delta_AIC_vs_LFR<-NA_real_
  for(nm in cfg$data_names){g<-a$AIC[a$Dataset==nm&a$Model=='LFR'];if(length(g)==1L)a$Delta_AIC_vs_LFR[a$Dataset==nm]<-a$AIC[a$Dataset==nm]-g}
  write.csv(a,file.path(cfg$out,'ALL_MODEL_RESULTS.csv'),row.names=FALSE)
  write.csv(if(length(failed))do.call(rbind,failed)else data.frame(Dataset=character(),Model=character(),Reason=character()),file.path(cfg$out,'Fit_failures.csv'),row.names=FALSE)
  list(audit=a,fits=fs,settings=cfg)
}
# Plot/report from stored fits: no selective refitting.
report_complete <- function(res,cfg=res$settings){
 dir.create(cfg$out,recursive=TRUE,showWarnings=FALSE)
 for(nm in intersect(cfg$paper_data,names(res$fits))){
   x<-sort(DATA[[nm]]);a<-res$audit[res$audit$Dataset==nm,,drop=FALSE];fs<-res$fits[[nm]]
   ids<-intersect(cfg$table_models,a$Model);d<-a[match(ids,a$Model),,drop=FALSE];if(!length(ids))next
   rr<-vapply(seq_len(nrow(d)),function(i)texrow(c(MODEL_LABEL[d$Model[i]],fmt4(unlist(d[i,c('AIC','AICC','BIC','HQIC','KS','AD','CvM','KS_p')])))),character(1))
   write_tex(c('Model','AIC','AICc','BIC','HQIC','KS','AD','CvM','$p_{KS}$'),rr,file.path(cfg$out,paste0(nm,'_comparison.tex')),paste('Complete-sample model comparison for',DATA_LABEL[nm],'. Bootstrap p-values are shown only for calibrated models.'),paste0('tab:fit_',nm))
   write.csv(d,file.path(cfg$out,paste0(nm,'_selected.csv')),row.names=FALSE)
   ids<-intersect(cfg$plot_models,names(fs));if(!length(ids))next
   colors<-setNames(grDevices::hcl.colors(length(MODELS),'Dark 3'),MODELS);colors['LFR']<-'black'
   xx<-seq(min(x)*.02,max(x)*1.08,length.out=500);u<-(seq_along(x)-.5)/length(x)
   for(typ in cfg$plot_types){
     nc<-min(cfg$plot_cols,length(ids));nr<-ceiling(length(ids)/nc);diag<-typ%in%c('qq','pp')
     grDevices::pdf(file.path(cfg$out,paste0(nm,'_',typ,'.pdf')),width=if(diag)2.5*nc else 8,height=if(diag)2.5*nr else 5.8,useDingbats=FALSE)
     tryCatch({
       if(diag){par(mfrow=c(nr,nc),mar=c(3.5,3.5,2,1));for(id in ids){v<-if(typ=='qq')fs[[id]]$Q(u)else fs[[id]]$F(x);z<-if(typ=='qq')x else u;lim<-range(c(v,z));plot(v,z,asp=1,xlim=lim,ylim=lim,pch=16,cex=.6,col=colors[id],main=MODEL_LABEL[id],xlab=if(typ=='qq')'Theoretical quantiles'else'Fitted probabilities',ylab=if(typ=='qq')'Observed quantiles'else'Empirical probabilities');abline(0,1,lty=2,col='grey40')}}else{
         par(mar=c(5,4.5,2,1));if(typ=='pdf'){h<-hist(x,plot=FALSE,breaks='FD');ymax<-max(c(h$density,unlist(lapply(fs[ids],function(f)f$D(xx)))));hist(x,probability=TRUE,breaks=h$breaks,col='grey90',border='white',main=DATA_LABEL[nm],xlab='Recorded time / units',ylim=c(0,ymax*1.04))}else{plot(xx,xx,type='n',ylim=c(0,1),main=DATA_LABEL[nm],xlab='Recorded time / units',ylab=if(typ=='cdf')'CDF'else'Survival');g<-sort(unique(c(0,x,xx)));lines(g,if(typ=='cdf')ecdf(x)(g)else 1-ecdf(x)(g),type='s',col='grey50')}
         for(id in ids){f<-fs[[id]];v<-switch(typ,pdf=f$D(xx),cdf=f$F(xx),survival=1-f$F(xx));lines(xx,v,col=colors[id],lwd=if(id=='LFR')2.5 else 1.2,lty=if(id=='LFR')1 else 2)}
         legend('topright',legend=MODEL_LABEL[ids],col=colors[ids],lty=ifelse(ids=='LFR',1,2),lwd=1.4,cex=.8,ncol=2,bty='n')
       }
     },error=function(e)warning(nm,' / ',typ,': ',conditionMessage(e)),finally=grDevices::dev.off())
   }
 }
 invisible(res)
}
# Analysis of LFR under artificial IAT-II PCS. Retain all 4 estimators and 4 intervals.
run_censored <- function(cfg){
 dir.create(cfg$out,recursive=TRUE,showWarnings=FALSE);rows<-list();des<-list();errs<-list()
 if(!all(cfg$paper_data%in%c('D58','D35','D30')))warning('Censored examples are predefined for D58, D35, D30 only; new datasets require an explicit censoring design and tie policy.')
 for(sc in FIXED){nm<-sc$Dataset;if(!nm%in%cfg$paper_data)next;message('Censored: ',nm,' / ',sc$Scheme)
   ans<-tryCatch({
    q<-if(cfg$use_fixed)sc else construct_sample(DATA[[nm]],sc,sc$Seed)
    s<-sample_record(q$y,q$r,q$Tstar,q$Rstar,q$Case);stopifnot(s$B+sum(s$r)+s$Rstar==sc$n)
    d<-data.frame(Dataset=nm,Scheme=sc$Scheme,n=sc$n,m=sc$m,T1=sc$T1,T2=sc$T2,A=s$A,B=s$B,Tstar=s$Tstar,Rstar=s$Rstar,Case=s$case,Seed=sc$Seed,Failures=paste(s$y,collapse=';'),Removals=paste(s$r,collapse=';'),Plan=paste(q$R,collapse=';'))
    f<-fit_classical(s,'MLE');g<-fit_classical(s,'MPS');stopifnot(f$ok,g$ok)
    ex<-exact_ref(s,LFR_PRIOR,cfg$t0);init<-if(all(f$p>0))f$p else c(1/s$Tstar,1/s$Tstar^2)
    set.seed(sc$Seed+30000000L);ch<-mcmc(s,LFR_PRIOR,init,cfg$N,cfg$burn,cfg$thin);v<-derived(ch$draw,cfg$t0)
    set.seed(sc$Seed+40000000L);is<-importance(s,LFR_PRIOR,cfg$IS,cfg$t0,init)
    fits<-list(MLE=list(est=quantities(f$p,cfg$t0),ci=profile_intervals(f,s,'MLE',cfg$t0)),MPS=list(est=quantities(g$p,cfg$t0),ci=profile_intervals(g,s,'MPS',cfg$t0)),B_MCMC=list(est=colMeans(v),ci=t(apply(v,2,hpd))),B_IS=list(est=is$est,ci=is$ci))
    a<-do.call(rbind,lapply(names(fits),function(id){z<-fits[[id]];data.frame(Dataset=nm,Scheme=sc$Scheme,Method=id,Quantity=LFR_PARAMETERS,Estimate=as.numeric(z$est),Lower=z$ci[,1],Upper=z$ci[,2],Exact=as.numeric(ex),Accept_alpha=ch$accept[1],Accept_beta=ch$accept[2],IS_ESS=is$ess,IS_max_weight=is$max_weight,Chain_ESS=apply(v,2,ess))}))
    stopifnot(all(is.finite(a$Estimate)),all(is.finite(a$Lower)),all(is.finite(a$Upper)),all(a$Upper>=a$Lower));list(a=a,d=d)
   },error=function(e)e)
   if(inherits(ans,'error')){errs[[length(errs)+1L]]<-data.frame(Dataset=nm,Scheme=sc$Scheme,Reason=conditionMessage(ans));next}
   rows[[length(rows)+1L]]<-ans$a;des[[length(des)+1L]]<-ans$d
 }
 write.csv(if(length(errs))do.call(rbind,errs)else data.frame(Dataset=character(),Scheme=character(),Reason=character()),file.path(cfg$out,'Censor_errors.csv'),row.names=FALSE)
 if(!length(rows))return(invisible(NULL))
 a<-do.call(rbind,rows);d<-do.call(rbind,des);write.csv(d,file.path(cfg$out,'Censor_design.csv'),row.names=FALSE);write.csv(a,file.path(cfg$out,'Censor_estimates.csv'),row.names=FALSE)
 cr<-vapply(seq_len(nrow(d)),function(i){v<-unlist(d[i,c('Dataset','Scheme','n','m','T1','T2','A','B','Tstar','Rstar','Case')]);texrow(v)},character(1))
 write_tex(c('Data','Scheme','$n$','$m$','$T_1$','$T_2$','$A$','$B$','$T^*$','$R^*$','Case'),cr,file.path(cfg$out,'Real_censor_table.tex'),'Constructed IAT-II PCS samples.','tab:real_censor_design')
 for(j in 1:2){qs<-if(j==1)c('alpha','beta')else c('S','h');ql<-if(j==1)c('$\\alpha$','$\\beta$')else c(sprintf('$S(%g)$',cfg$t0),sprintf('$h(%g)$',cfg$t0));rr<-character()
  for(i in seq_len(nrow(d)))for(k in 1:2){z<-a[a$Dataset==d$Dataset[i]&a$Scheme==d$Scheme[i]&a$Quantity==qs[k],];z<-z[match(LFR_METHODS,z$Method),];cells<-sprintf('%s [%s, %s]',fmt4(z$Estimate),fmt4(z$Lower),fmt4(z$Upper));cells<-c(if(k==1)d$Dataset[i]else'',if(k==1)d$Scheme[i]else'',ql[k],cells);  rr<-c(rr,texrow(cells))}
  write_tex(c('Data','Scheme','Est.','MLE','MPS','B-MCMC','B-IS'),rr,file.path(cfg$out,if(j==1)'Real_parameter_table.tex'else'Real_function_table.tex'),if(j==1)'Parameter estimates and nominal 95\\% intervals.'else'Reliability and hazard estimates and nominal 95\\% intervals.',if(j==1)'tab:real_param'else'tab:real_functions')
 }
 invisible(list(design=d,estimates=a))
}
make_config <- function(out="R_Final", B=3000L) {
 cfg <- REAL_SETTINGS; cfg$out <- out; cfg$B <- as.integer(B)
 dir.create(out, recursive=TRUE, showWarnings=FALSE)
 writeLines(capture.output(sessionInfo()),file.path(out,'sessionInfo.txt'))
 cfg
}
run_complete_tables <- function(B=3000L,out="R_Final") {
 cfg <- make_config(out,B)
 r<-fit_all(cfg);report_complete(r,cfg);saveRDS(r,file.path(out,'Complete_fits.rds'))
 stopifnot(nrow(r$audit)==24)
 a<-r$audit; write.csv(a[,c('Dataset','Model','KS','KS_p','Boot_fail','KS_p_low','KS_p_high')],file.path(out,'Bootstrap_KS.csv'),row.names=FALSE)
 rr<-vapply(MODELS,function(id){cells<-unlist(lapply(cfg$paper_data,function(nm){v<-a[a$Dataset==nm&a$Model==id,];c(fmt4(v$AIC),fmt4(v$BIC),fmt4(v$KS),fmt4(v$KS_p))}));texrow(c(MODEL_LABEL[id],cells))},character(1))
 write_tex(c('Model',unlist(lapply(c('I','II','III'),function(d)paste(d,c('AIC','BIC','KS','$p$'))))),rr,file.path(out,'Real_fit_table.tex'),'Complete-sample model comparison with refitted bootstrap KS.','tab:real_fit')
 if(any(a$Boot_fail>0))warning('Bootstrap failures: inspect bounds; do not publish missing p-values.')
 invisible(r)
}
run_censor_tables <- function(out="R_Final") {
 cfg <- make_config(out)
 z <- run_censored(cfg)
 stopifnot(nrow(z$design)==17,nrow(z$estimates)==272)
 invisible(z)
}
run_sensitivity <- function(out="R_Final") {
 cfg <- make_config(out)
 sr<-list()
 for(i in seq_along(FIXED)) {
  sc<-FIXED[[i]]; ss<-sample_record(sc$y,sc$r,sc$Tstar,sc$Rstar,sc$Case); scale<-mean(DATA[[sc$Dataset]])
  for(kind in c('Original','Scaled')) {
   pr<-LFR_PRIOR; if(kind=='Scaled'){pr$alpha['rate']<-1.5*scale;pr$beta['rate']<-1.5*scale^2}
   zz<-prior_parts(ss,pr); lc<-c(0,rep(-Inf,ss$B));for(j in seq_along(ss$y))for(k in j:1)lc[k+1L]<-logsumexp(c(lc[k+1L],lc[k]+log(ss$y[j])))
   k<-0:ss$B; aa<-zz$a[1]+ss$B-k;bb<-zz$a[2]+k;lw<-lc+lgamma(aa)-aa*log(zz$r[1])+lgamma(bb)-bb*log(zz$r[2]);w<-exp(lw-logsumexp(lw))
   set.seed(20261224L+i*10L+match(kind,c('Original','Scaled'))); j<-sample.int(length(w),200000L,replace=TRUE,prob=w); v<-derived(cbind(rgamma(length(j),aa[j],rate=zz$r[1]),rgamma(length(j),bb[j],rate=zz$r[2])),cfg$t0);ci<-t(apply(v,2,hpd))
   sr[[length(sr)+1L]]<-data.frame(Dataset=sc$Dataset,Scheme=sc$Scheme,Scale=scale,Prior=kind,Quantity=LFR_PARAMETERS,Estimate=as.numeric(exact_ref(ss,pr,cfg$t0)),Lower=ci[,1],Upper=ci[,2])
  }
 }
 write.csv(do.call(rbind,sr),file.path(out,'Scale_prior_sensitivity.csv'),row.names=FALSE)
 invisible(do.call(rbind,sr))
}
run_real_data <- function(B=3000L,out="R_Final") {
 z <- run_censor_tables(out)
 run_sensitivity(out)
 r <- run_complete_tables(B,out)
 plot_lfr(out)
 invisible(list(censored=z,complete=r))
}

plot_lfr <- function(out = "R_results") {
  
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  
  pdf(
    file.path(out, "Real_data_fit.pdf"),
    width = 9,
    height = 9.5,
    useDingbats = FALSE
  )
  
  on.exit(dev.off())
  
  # ==========================================================
  # Layout: nine panels and a separate legend
  # ==========================================================
  
  layout(
    matrix(
      c(1,  2,  3,
        4,  5,  6,
        7,  8,  9,
        10, 10, 10),
      nrow = 4,
      byrow = TRUE
    ),
    heights = c(1, 1, 1, 0.25)
  )
  
  par(
    mar = c(3.5, 3.5, 2.5, 1),
    oma = c(0.5, 0, 2, 0),
    mgp = c(2.1, 0.65, 0),
    tcl = -0.25
  )
  
  # ==========================================================
  # Colours
  # ==========================================================
  
  blue  <- "#216582"
  gray  <- "#747d85"
  brown <- "#a76a37"
  dark  <- "#25313b"
  
  # ==========================================================
  # Main panels
  # ==========================================================
  
  for (i in seq_along(DATA)) {
    
    x <- sort(DATA[[i]])
    n <- length(x)
    
    f <- fit_lfr_complete(x)
    p <- f$par
    
    lim <- c(10.2, 9, 4.95)[i]
    t <- seq(0, lim, length.out = 500)
    
    ttl <- function(j) {
      sprintf(
        "(%s) Data %s (n = %d)",
        letters[3 * (i - 1) + j],
        c("I", "II", "III")[i],
        n
      )
    }
    
    # --------------------------------------------------------
    # Column 1: Empirical and fitted CDF
    # --------------------------------------------------------
    
    plot(
      t, f$F(t),
      type = "n",
      xlim = c(0, lim),
      ylim = c(0, 1),
      xlab = "Lifetime (recorded units)",
      ylab = "CDF",
      main = ttl(1),
      bty = "l"
    )
    
    grid(col = "grey90")
    
    lines(
      c(0, x, lim),
      c(0, seq_len(n) / n, 1),
      type = "s",
      col = dark,
      lwd = 1
    )
    
    lines(
      t, f$F(t),
      col = blue,
      lwd = 2
    )
    
    # --------------------------------------------------------
    # Column 2: LFR Q-Q plot
    # --------------------------------------------------------
    
    q <- f$Q((seq_len(n) - 0.5) / n)
    
    plot(
      q, x,
      type = "n",
      xlim = c(0, lim),
      ylim = c(0, lim),
      xlab = "Theoretical quantiles",
      ylab = "Observed quantiles",
      main = ttl(2),
      bty = "l"
    )
    
    grid(col = "grey90")
    
    abline(
      0, 1,
      lty = 2,
      col = gray,
      lwd = 1
    )
    
    points(
      q, x,
      pch = 16,
      col = blue,
      cex = 0.65
    )
    
    # --------------------------------------------------------
    # Column 3: Likelihood contours
    # --------------------------------------------------------
    
    a <- seq(
      0,
      c(0.76, 1.02, 1.1)[i],
      length.out = 350
    )
    
    b <- seq(
      0,
      c(0.20, 0.28, 0.92)[i],
      length.out = 350
    )
    
    lr <- outer(
      a, b,
      Vectorize(function(aa, bb) {
        
        2 * (
          f$ll -
            sum(log(aa + bb * x)) +
            aa * sum(x) +
            bb * sum(x * x) / 2
        )
        
      })
    )
    
    lr[!is.finite(lr)] <- 1e6
    
    # Finite breaks required by image()
    
    upper_break <- max(9.21, lr) + 1
    
    image(
      a, b, lr,
      breaks = c(-1, 2.30, 5.99, 9.21, upper_break),
      col = c(
        "#dcecf2",
        "#edf1f2",
        "#f7f2e9",
        "white"
      ),
      xlab = expression(alpha),
      ylab = expression(beta),
      main = ttl(3),
      bty = "l"
    )
    
    contour(
      a, b, lr,
      levels = c(2.30, 5.99, 9.21),
      add = TRUE,
      drawlabels = FALSE,
      col = c(blue, gray, brown),
      lty = c(1, 2, 4),
      lwd = 1.5
    )
    
    points(
      p[1], p[2],
      pch = 8,
      col = dark,
      cex = 1
    )
  }
  
  # ==========================================================
  # Column headings
  # ==========================================================
  
  mtext(
    "Empirical and fitted CDF",
    outer = TRUE,
    side = 3,
    at = 1 / 6,
    line = 0.4,
    font = 2,
    cex = 1.05
  )
  
  mtext(
    "LFR Q-Q plot",
    outer = TRUE,
    side = 3,
    at = 0.5,
    line = 0.4,
    font = 2,
    cex = 1.05
  )
  
  mtext(
    "Likelihood contours",
    outer = TRUE,
    side = 3,
    at = 5 / 6,
    line = 0.4,
    font = 2,
    cex = 1.05
  )
  
  # ==========================================================
  # Shared legend: separate bottom panel
  # ==========================================================
  
  par(mar = c(0, 0, 0, 0))
  
  plot.new()
  
  legend(
    "center",
    
    legend = c(
      "Empirical CDF",
      "Fitted LFR",
      "Observed quantiles",
      "Identity line",
      "LR = 2.30",
      "LR = 5.99",
      "LR = 9.21",
      "MLE"
    ),
    
    col = c(
      dark, blue,
      blue, gray,
      blue, gray,
      brown, dark
    ),
    
    lty = c(
      1, 1,
      NA, 2,
      1, 2,
      4, NA
    ),
    
    pch = c(
      NA, NA,
      16, NA,
      NA, NA,
      NA, 8
    ),
    
    lwd = c(
      1, 2,
      1, 1,
      1.5, 1.5,
      1.5, 1
    ),
    
    pt.cex = c(
      1, 1,
      0.8, 1,
      1, 1,
      1, 1
    ),
    
    ncol = 4,
    bty = "n",
    cex = 1,
    seg.len = 2.5,
    x.intersp = 0.8,
    y.intersp = 1.4
  )
  
  invisible(NULL)
}
# =====================================================================
# RUN COMMANDS: select one line (without #) and press Ctrl+Enter in RStudio.
# Source this file first; the commands below are intentionally commented.
# =====================================================================
# run_complete_tables(B=20L, out="R_Pilot")
 run_complete_tables(B=3000L, out="R_Final")
 run_censor_tables(out="R_Final")
# run_sensitivity(out="R_Final")
 plot_lfr(out="R_Final")
# run_real_data(B=3000L, out="R_Final")

 
